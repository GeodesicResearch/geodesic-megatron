"""The ``[routed-tokens]`` report: the routed tokens that each expert-parallel rank receives in every MoE layer, the
busiest rank's share, and a digest of the router's expert bias. The line and its fields are described in
docs/isambard/training-pipeline.md (Routed tokens).

Public names:
- ``tokens_per_rank``: the tokens each expert-parallel rank receives, from the tokens per expert
- ``RoutedTokenCounter``: the router hooks and the step's counters of a rank's model chunks, and the digests of their
  routers' expert bias
- ``RoutedTokenShareCallback``: the reports at each training log iteration
"""

from __future__ import annotations

import hashlib

import torch
from scripts.telemetry.stage_record import print_stage_lines

from megatron.bridge.training.callbacks import Callback


def tokens_per_rank(tokens_per_expert: torch.Tensor, expert_parallel_size: int) -> torch.Tensor:
    """The tokens each expert-parallel rank receives: the sums over its contiguous block of experts."""
    if tokens_per_expert.numel() % expert_parallel_size:
        raise ValueError(
            f"{tokens_per_expert.numel()} experts do not split evenly over {expert_parallel_size} expert-parallel ranks"
        )
    return tokens_per_expert.reshape(expert_parallel_size, -1).sum(dim=1)


def _count_routed_tokens(counts: torch.Tensor):
    """A forward hook for a router that adds its routing map's column sums into ``counts``. It returns nothing, because
    a forward hook's return value replaces the module's output."""

    def hook(_module, _inputs, outputs) -> None:
        counts.add_(outputs[1].sum(dim=0))

    return hook


class RoutedTokenCounter:
    """Hooks on every router of a rank's model chunks that count the step's routed tokens per expert, layer by layer.

    A router returns ``(probs, routing_map)``, with one row per token and one column per expert, and its hook adds the
    map's column sums into the layer's counter. ``shares`` sums the counters over the expert-parallel group, which gives
    each expert the tokens the whole group sent it; expert-parallel rank r owns the contiguous experts ``r * L`` to
    ``(r + 1) * L - 1``, so the sums over those blocks are the tokens each rank received. Under the MoE recompute the
    router runs again in the backward pass, which doubles every count of the layer alike and leaves the share as it is.
    """

    def __init__(self, model_chunks: list) -> None:
        from megatron.core.transformer.moe.router import TopKRouter

        self.layers: list[tuple[int, torch.Tensor]] = []
        self.routers: list[TopKRouter] = []
        for chunk in model_chunks:
            for module in chunk.modules():
                if not isinstance(module, TopKRouter):
                    continue
                counts = torch.zeros(
                    module.config.num_moe_experts, dtype=torch.int64, device=torch.cuda.current_device()
                )
                self.layers.append((module.layer_number, counts))
                self.routers.append(module)
                module.register_forward_hook(_count_routed_tokens(counts))

    def reset(self) -> None:
        """Start the counts of a new step."""
        for _, counts in self.layers:
            counts.zero_()

    def bias_digests(self) -> list[str | None]:
        """Per MoE layer, the first 16 hexadecimal digits of the SHA-256 of the router's expert bias as float32 bytes
        (None for a router without expert bias): equal digests mean biases equal in every bit. The bias is replicated
        over the stage's ranks, so this rank's copy stands for the stage."""
        return [
            None
            if router.expert_bias is None
            else hashlib.sha256(router.expert_bias.detach().to(torch.float32).cpu().numpy().tobytes()).hexdigest()[:16]
            for router in self.routers
        ]

    def shares(self, expert_group, expert_data_group) -> list[tuple[int, int, float, float, float]]:
        """Per MoE layer: (layer number, largest count, mean count, share, largest share over the stage's expert
        groups). Every rank of the stage must call it, because it reduces over both groups."""
        if not self.layers:
            return []
        totals = torch.stack([counts for _, counts in self.layers])
        torch.distributed.all_reduce(totals, group=expert_group)
        size = torch.distributed.get_world_size(group=expert_group)
        received = torch.stack([tokens_per_rank(row, size) for row in totals]).double()
        largest, mean = received.max(dim=1).values, received.mean(dim=1)
        share = largest / mean.clamp(min=1.0)
        stage_share = share.clone()
        torch.distributed.all_reduce(stage_share, op=torch.distributed.ReduceOp.MAX, group=expert_data_group)
        return [
            (layer, int(big), float(avg), float(own), float(worst))
            for (layer, _), big, avg, own, worst in zip(
                self.layers, largest.tolist(), mean.tolist(), share.tolist(), stage_share.tolist()
            )
        ]


class RoutedTokenShareCallback(Callback):
    """Print ``[routed-tokens] iteration <n> pp_stage=<s>: <line>`` for every pipeline stage at each report iteration."""

    def __init__(self, report_interval: int) -> None:
        if report_interval < 1:
            raise ValueError(f"the report interval must be at least 1, not {report_interval}")
        self.report_interval = report_interval
        self.counter: RoutedTokenCounter | None = None
        self.active = False
        self.iteration = 0

    def on_train_start(self, ctx) -> None:
        """Hook every router of this rank's model chunks, and find whether any rank of the run holds a MoE layer: a
        model without one reports nothing."""
        self.counter = RoutedTokenCounter(ctx.model)
        moe_layers = torch.tensor([len(self.counter.layers)], device=torch.cuda.current_device())
        torch.distributed.all_reduce(moe_layers, op=torch.distributed.ReduceOp.MAX)
        self.active = bool(moe_layers.item())

    def on_train_step_start(self, ctx) -> None:
        """Start the counts of the iteration about to run."""
        self.counter.reset()
        self.iteration = ctx.state.train_state.step + 1

    def on_train_step_end(self, ctx) -> None:
        """At a report iteration, reduce the counts over the expert groups and print each stage's line on rank 0."""
        from megatron.core import parallel_state

        if not self.active or self.iteration % self.report_interval:
            return
        rows = self.counter.shares(
            parallel_state.get_expert_model_parallel_group(), parallel_state.get_expert_data_parallel_group()
        )
        line = "; ".join(
            f"layer {layer} largest {largest} mean {mean:.1f} share {share:.3f} stage share {stage_share:.3f}"
            + ("" if digest is None else f" bias {digest}")
            for (layer, largest, mean, share, stage_share), digest in zip(rows, self.counter.bias_digests())
        )
        print_stage_lines(f"[routed-tokens] iteration {self.iteration}", line or "moe_layers=0")
