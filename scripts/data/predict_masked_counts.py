#!/usr/bin/env python3
# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Predict a training run's exact per-iteration token-masking counts from its data, before it trains.

The run's training dataset is built on CPU as its launch builds it (``run_training_data.py``). Every data-parallel
rank's loader is built by the loader's own builder (``build_data_loader``) over that dataset at the sample the
iteration range starts from, and each iteration takes, from every rank's loader, the run's microbatches per replica,
as the training loop does. Each microbatch's labels and loss mask go through the training step's own token-masking
code (``apply_token_masking``, then the stats' report), the reports of an iteration are summed, and the sums are read
as the monitor reads them for its ``[token-masking-counts]`` line (``TokenMaskingCounts.from_sums``). So the
prediction is that line, iteration by iteration, for the same config on the same number of GPUs: the counts are
totals over the global batch, so they do not depend on how a rank splits its microbatch across context-parallel
ranks. A config whose ``launch_width:`` block fixes the width it trains at is predicted at that width only: its
world size, and the data-parallel size its parallelism gives there (``run_training_data.data_parallel_size``).

The samples are read in this process, or with ``--read-workers N`` by N processes that read them in the order the
samplers draw them. A sample costs one read for each document it spans, so where each read waits on the storage (a
network filesystem), the workers' reads overlap. The counts do not depend on which process reads a sample.

The output is JSON lines: an ``inputs`` record (the config, its sha256, the resolved settings the counts depend on,
the GPUs and data-parallel width, the code revision), then one record per iteration with the six counts. An existing
output is refused.

    python scripts/data/predict_masked_counts.py <config.yaml> --model nano --mode pretrain --gpus 512 \\
        --iterations 1 29881 --read-workers 32 --out <counts.jsonl>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from megatron.bridge.training.token_masking.hook import TokenMaskingCounts, apply_token_masking
from megatron.bridge.training.token_masking.resolution import ResolvedTokenMasking, resolve_token_masking


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from scripts.data.file_digest import file_sha256  # noqa: E402
from scripts.data.run_training_data import (  # noqa: E402
    BIN_IDX_MODES,
    MODELS,
    build_training_dataset,
    data_parallel_loaders,
    data_parallel_size,
    iteration_first_sample,
    microbatches_per_replica,
    require_trained_iterations,
    resolve_run_config,
    run_inputs,
)
from scripts.telemetry.code_revision import code_revision  # noqa: E402


logger: logging.Logger = logging.getLogger(__name__)


def resolved_token_masking(cfg) -> ResolvedTokenMasking:
    """The run's token-masking decision as its setup resolves it, on the CPU; refused when it measures no ids."""
    resolved = resolve_token_masking(
        cfg.token_masking,
        cfg.dataset.tokenizer,
        cfg.tokenizer.tokenizer_type,
        cfg.tokenizer.tokenizer_model,
        torch.device("cpu"),
    )
    if resolved.ids_tensor is None:
        raise ValueError("the config measures no token ids, so its run logs no token-masking counts to predict")
    return resolved


def global_batch_counts(microbatches: list[dict], resolved: ResolvedTokenMasking) -> TokenMaskingCounts:
    """One global batch's counts: each microbatch through the step's masking, the reports summed, read as the monitor
    reads them."""
    sums: dict[str, torch.Tensor] = {}
    for batch in microbatches:
        loss_mask, stats = apply_token_masking(batch["labels"], batch["loss_mask"], resolved)
        report = stats.report(loss_mask, torch.zeros(batch["labels"].shape))
        for key, value in report.items():
            sums[key] = value if key not in sums else sums[key] + value
    return TokenMaskingCounts.from_sums(sums)


def read_samples(dataset, microbatches: Iterable[list[int]], read_workers: int) -> Iterator[list[dict]]:
    """Each microbatch's samples of ``dataset``, in the order ``microbatches`` names them: read in this process when
    ``read_workers`` is 0, else by that many processes of a loader that only reads them."""
    if read_workers == 0:
        return ([dataset[index] for index in indices] for indices in microbatches)
    return iter(
        DataLoader(
            dataset,
            batch_sampler=microbatches,
            num_workers=read_workers,
            collate_fn=list,
            multiprocessing_context="fork",
        )
    )


def predict(cfg, gpus: int, first: int, last: int, read_workers: int) -> Iterator[tuple[int, TokenMaskingCounts]]:
    """The counts the run of ``cfg`` on ``gpus`` GPUs logs at each iteration ``first`` .. ``last`` (as the log numbers
    them: the first iteration of a run from its start is 1, of a run resumed at step s it is s + 1), its samples read
    by ``read_workers`` processes (0 reads them in this one)."""
    if read_workers < 0:
        raise ValueError(f"read_workers is {read_workers}; it counts processes, so it cannot be negative")
    require_trained_iterations(cfg, first, last)
    if cfg.train.decrease_batch_size_if_needed:
        raise ValueError(
            "train.decrease_batch_size_if_needed trains a smaller batch than the config states; not predicted"
        )
    resolved = resolved_token_masking(cfg)
    data_parallel = cfg.get_data_parallel_size(gpus)
    microbatches = microbatches_per_replica(cfg.train.global_batch_size, cfg.train.micro_batch_size, data_parallel)
    train_ds, _, first_sample = build_training_dataset(cfg)
    loaders = data_parallel_loaders(cfg, train_ds, iteration_first_sample(cfg, first_sample, first), data_parallel)
    # Each loader's own sampler and collation. Its samples are read by read_samples rather than by the loader's worker
    # processes, which would be data_parallel x num_workers processes for samples that do not depend on which process
    # reads them.
    readers = [(iter(loader.batch_sampler), loader.collate_fn) for loader in loaders]
    drawn = (next(sampler) for _ in range(first, last + 1) for sampler, _ in readers for _ in range(microbatches))
    samples = read_samples(train_ds, drawn, read_workers)
    collates = [collate for _, collate in readers for _ in range(microbatches)]
    for iteration in range(first, last + 1):
        batches = [collate(next(samples)) for collate in collates]
        yield iteration, global_batch_counts(batches, resolved)


def write_prediction(out: Path, inputs: dict, counts: Iterable[tuple[int, TokenMaskingCounts]]) -> None:
    """Write a prediction as JSON lines: the ``inputs`` record, then one record per iteration with its six counts,
    each on disk before the next is predicted. An existing file is refused."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as lines:
        lines.write(json.dumps({"inputs": inputs}) + "\n")
        for iteration, iteration_counts in counts:
            lines.write(json.dumps({"iteration": iteration, **asdict(iteration_counts)}) + "\n")
            lines.flush()


def logged_progress(
    counts: Iterable[tuple[int, TokenMaskingCounts]], first: int, last: int
) -> Iterator[tuple[int, TokenMaskingCounts]]:
    """``counts`` as given, the first, every hundredth and the last iteration's logged as they pass."""
    for iteration, iteration_counts in counts:
        if iteration == first or iteration % 100 == 0 or iteration == last:
            logger.info(f"iteration {iteration}: {iteration_counts.log_fields()}")
        yield iteration, iteration_counts


def main(argv: list[str] | None = None) -> int:
    """Predict the counts of an iteration range and write them as JSON lines."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="the run's override YAML, exactly as the launch passes it")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--mode", required=True, choices=BIN_IDX_MODES)
    parser.add_argument("--gpus", type=int, required=True, help="the GPUs the run trains on")
    parser.add_argument("--iterations", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    parser.add_argument(
        "--read-workers", type=int, default=0, help="processes that read the samples (0, the default: this one)"
    )
    parser.add_argument("--out", type=Path, required=True, help="the JSON-lines file to write; must not exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; a prediction is never overwritten")

    cfg = resolve_run_config(args.config, args.model, args.mode)
    data_parallel = data_parallel_size(args.config, cfg, args.gpus)
    first, last = args.iterations
    inputs = {
        "config": str(Path(args.config).resolve()),
        "config_sha256": file_sha256(args.config),
        "model": args.model,
        "mode": args.mode,
        "gpus": args.gpus,
        "data_parallel_size": data_parallel,
        "iterations": [first, last],
        "token_masking": {"enabled": cfg.token_masking.enabled, "measured": cfg.token_masking.measured_token_ids},
        "run": run_inputs(cfg),
        "code_revision": code_revision(REPO_ROOT),
    }
    counts = predict(cfg, args.gpus, first, last, args.read_workers)
    write_prediction(args.out, inputs, logged_progress(counts, first, last))
    logger.info(f"prediction written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
