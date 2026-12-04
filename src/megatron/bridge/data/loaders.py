# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import signal
from functools import partial
from typing import Any, Callable, Iterable, Iterator, Optional, Union

import torch
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.rerun_state_machine import RerunDataIterator
from torch.utils.data import DataLoader

from megatron.bridge.data.samplers import build_pretraining_data_loader
from megatron.bridge.training.config import ConfigContainer, DatasetProvider, GPTDatasetConfig
from megatron.bridge.training.state import TrainState
from megatron.bridge.training.utils.sig_utils import DistributedSignalHandler
from megatron.bridge.utils.common_utils import print_rank_0


def get_blend_and_blend_per_split(
    data_paths: Optional[list[str]] = None,
    data_args_path: Optional[str] = None,
    per_split_data_args_path: Optional[str] = None,
    train_data_paths: Optional[list[str]] = None,
    valid_data_paths: Optional[list[str]] = None,
    test_data_paths: Optional[list[str]] = None,
) -> tuple[Optional[list[str]], Optional[list[list[str]]]]:
    """Determine dataset blends from command-line arguments or config files.

    Parses different ways dataset paths/weights can be specified (single list,
    per-split lists, config files) and returns the blend information.

    Args:
        data_paths: List of paths/weights for a single blended dataset.
        data_args_path: Path to a file containing data paths/weights for a single blend.
        per_split_data_args_path: Path to a JSON file containing train/valid/test splits,
                                  each with its own list of paths/weights.
        train_data_paths: List of paths/weights specifically for the training split.
        valid_data_paths: List of paths/weights specifically for the validation split.
        test_data_paths: List of paths/weights specifically for the test split.

    Returns:
        A tuple (blend, blend_per_split):
        - blend: A list representing a single data blend, or None.
        - blend_per_split: A list containing blends for train, valid, test splits, or None.
                         Only one of `blend` or `blend_per_split` will be non-None.
    """
    use_data_path = data_paths is not None or data_args_path is not None
    use_per_split_data_path = (
        any(elt is not None for elt in [train_data_paths, valid_data_paths, test_data_paths])
        or per_split_data_args_path is not None
    )

    blend = None
    blend_per_split = None
    if use_data_path:
        if data_args_path is not None:
            assert data_paths is None
            with open(data_args_path, "r") as f:
                blend = get_blend_from_list(f.read().split())
        else:
            assert data_paths is not None
            blend = get_blend_from_list(data_paths)
    elif use_per_split_data_path:
        if per_split_data_args_path is not None:
            with open(per_split_data_args_path, "r") as f:
                per_split_data_args = json.load(f)
                # Each element in blend_per_split should be a list of files (and optional
                # weights), so split string if needed.
                for split in ["train", "valid", "test"]:
                    if isinstance(per_split_data_args[split], str):
                        per_split_data_args[split] = per_split_data_args[split].split()

                blend_per_split = [
                    get_blend_from_list(per_split_data_args["train"]),
                    get_blend_from_list(per_split_data_args["valid"]),
                    get_blend_from_list(per_split_data_args["test"]),
                ]
        else:
            blend_per_split = [
                get_blend_from_list(train_data_paths),
                get_blend_from_list(valid_data_paths),
                get_blend_from_list(test_data_paths),
            ]
    else:
        blend, blend_per_split = None, None

    return blend, blend_per_split


def cyclic_iter(iter: Iterable) -> Iterator:
    """Create an infinite iterator from a finite iterable."""
    while True:
        for x in iter:
            yield x


def get_train_valid_test_num_samples(cfg: ConfigContainer) -> tuple[int, int, int]:
    """Calculate the number of samples for train, validation, and test sets.

    Determines sample counts based on training mode either specified iterations or samples,
    global batch size, and evaluation interval/iterations specified in the config.

    Args:
        cfg: The main configuration container.

    Returns:
        A tuple (train_samples, valid_samples, test_samples).
    """

    # If train_samples is directly provided, use it
    if cfg.train.train_samples is not None:
        train_samples = cfg.train.train_samples
    else:
        # Otherwise fallback to calculating samples based on iterations and global batch size
        train_samples = cfg.train.train_iters * cfg.train.global_batch_size

    if cfg.validation.eval_interval:
        eval_iters = (cfg.train.train_iters // cfg.validation.eval_interval + 1) * cfg.validation.eval_iters
    else:
        eval_iters = 0
    test_iters = cfg.validation.eval_iters

    return (
        train_samples,
        eval_iters * cfg.train.global_batch_size,
        test_iters * cfg.train.global_batch_size,
    )


def get_train_data_window(cfg: ConfigContainer, train_state: TrainState) -> tuple[int, int]:
    """Size the training dataset and pick the sample the run reads first.

    A resumed run normally continues inside the dataset it was reading: the dataset holds every sample
    of the run and the sampler starts at ``consumed_train_samples``. With
    ``checkpoint.reset_data_position`` the run instead reads a dataset built for the samples it still
    has to train on, from its first sample. With ``checkpoint.data_origin_step`` as well, the dataset is
    built for the samples from that step to the end of the run, and the run reads it from the samples
    consumed since that step, so every job of a pass reads one dataset in turn.

    Args:
        cfg: The main configuration container.
        train_state: The training state after any checkpoint load.

    Returns:
        A tuple (train_dataset_size, first_sample).

    Raises:
        ValueError: If the data position is reset but the resumed run has nothing left to train, or the origin step
            lies past the resumed step, or the global batch size ramps up under an origin step.
    """
    whole_run = get_train_valid_test_num_samples(cfg)[0]
    if not cfg.checkpoint.reset_data_position:
        return whole_run, train_state.consumed_train_samples
    origin = cfg.checkpoint.data_origin_step
    if origin is None:
        origin_step, origin_samples = train_state.step, train_state.consumed_train_samples
    else:
        if cfg.train.rampup_batch_size is not None:
            raise ValueError(
                "checkpoint.data_origin_step counts the window in whole global batches, so it needs a constant "
                f"global batch size; train.rampup_batch_size is {cfg.train.rampup_batch_size}"
            )
        if origin > train_state.step:
            raise ValueError(
                f"checkpoint.data_origin_step {origin} lies past the resumed step {train_state.step}: the job would "
                "start before its own data window; load a checkpoint at or after the origin step"
            )
        origin_step, origin_samples = origin, origin * cfg.train.global_batch_size
    if cfg.train.train_samples is not None:
        window = cfg.train.train_samples - origin_samples
    else:
        window = (cfg.train.train_iters - origin_step) * cfg.train.global_batch_size
    first_sample = train_state.consumed_train_samples - origin_samples
    if window - first_sample <= 0:
        raise ValueError(
            f"checkpoint.reset_data_position: the resumed run is at step {train_state.step} "
            f"({train_state.consumed_train_samples} samples consumed) and has nothing left to train; "
            "raise train_iters (or train_samples) past the loaded checkpoint"
        )
    return window, first_sample


def build_train_valid_test_datasets(
    cfg: ConfigContainer,
    build_train_valid_test_datasets_provider: Callable,
    train_samples: Optional[int] = None,
) -> tuple[Any, Any, Any]:
    """Build train, validation, and test datasets using a provider function.

    Args:
        cfg: The main configuration container.
        build_train_valid_test_datasets_provider: A function that takes
            train_val_test_num_samples and dataset_config and returns the datasets.
        train_samples: Size of the training dataset. None sizes it for the whole run; see
            ``get_train_data_window`` for a run that resets its data position.

    Returns:
        A tuple (train_dataset, valid_dataset, test_dataset).
    """
    train_valid_test_num_samples = get_train_valid_test_num_samples(cfg)
    if train_samples is not None:
        train_valid_test_num_samples = (train_samples, *train_valid_test_num_samples[1:])
    print_rank_0(" > datasets target sizes (minimum size):")
    print_rank_0("    train:      {}".format(train_valid_test_num_samples[0]))
    print_rank_0("    validation: {}".format(train_valid_test_num_samples[1]))
    print_rank_0("    test:       {}".format(train_valid_test_num_samples[2]))
    return build_train_valid_test_datasets_provider(train_valid_test_num_samples, cfg.dataset)


def _install_exit_signal_handler(exit_signal: signal.Signals, _worker_id: int) -> None:
    """Handle the run's exit signal in a data-loader worker, as a worker init function."""
    DistributedSignalHandler(exit_signal).__enter__()


def build_data_loader(
    dataset: Any,
    consumed_samples: int,
    dataloader_type: str,
    cfg: ConfigContainer,
    data_parallel_rank: int,
    data_parallel_size: int,
    persistent_workers: bool,
    drop_last: bool = True,
) -> DataLoader | None:
    """Build a data loader over ``dataset`` the way every loader of a run is built.

    The loader reads with the run's micro and global batch sizes and its dataset config's workers, data sharding and
    memory pinning, collates with the dataset's own ``collate_fn`` when it has one, and, with
    ``train.exit_signal_handler_for_dataloader``, installs the exit-signal handler in each of its workers.

    Args:
        dataset: The dataset to read; None gives None.
        consumed_samples: The sample the sampler starts at.
        dataloader_type: ``single``, ``cyclic``, ``batch`` or ``external`` (see ``build_pretraining_data_loader``).
        cfg: The run's config.
        data_parallel_rank: This rank's index in the data-parallel group, whose share of every batch it reads.
        data_parallel_size: The size of the data-parallel group.
        persistent_workers: Keep the workers alive from one pass over the loader to the next.
        drop_last: Drop the last incomplete global batch, as the training and validation loaders do. False, for the
            ``batch`` type, pads it with samples that carry no loss, so every sample of the dataset is read.
    """
    worker_init_fn = (
        partial(_install_exit_signal_handler, cfg.train.exit_signal)
        if cfg.train.exit_signal_handler_for_dataloader
        else None
    )
    return build_pretraining_data_loader(
        dataset,
        consumed_samples,
        dataloader_type,
        cfg.train.micro_batch_size,
        cfg.dataset.num_workers,
        cfg.dataset.data_sharding,
        worker_init_fn=worker_init_fn,
        collate_fn=getattr(dataset, "collate_fn", None),
        pin_memory=cfg.dataset.pin_memory,
        persistent_workers=persistent_workers,
        data_parallel_rank=data_parallel_rank,
        data_parallel_size=data_parallel_size,
        drop_last=drop_last,
        global_batch_size=cfg.train.global_batch_size,
    )


def build_train_valid_test_data_loaders(
    cfg: ConfigContainer,
    train_state: TrainState,
    build_train_valid_test_datasets_provider: Callable,
    dp_group: torch.distributed.ProcessGroup,
) -> tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """Build train, validation, and test data loaders.

    First builds the datasets using the provided provider function, then constructs
    PyTorch DataLoaders with appropriate sampling and configuration.

    Args:
        cfg: The main configuration container.
        train_state: The current training state.
        build_train_valid_test_datasets_provider: A function to build the datasets.

    Returns:
        A tuple (train_dataloader, valid_dataloader, test_dataloader).
    """
    specialized_builder = _resolve_data_loader_builder(cfg)
    if specialized_builder is not None:
        train_dataloader, valid_dataloader, test_dataloader = specialized_builder(
            cfg=cfg,
            train_state=train_state,
            build_train_valid_test_datasets_provider=build_train_valid_test_datasets_provider,
            dp_group=dp_group,
        )
    else:
        (train_dataloader, valid_dataloader, test_dataloader) = (None, None, None)

        print_rank_0("> building train, validation, and test datasets ...")

        # Construct the data pipeline
        # Build datasets.
        train_samples, train_first_sample = get_train_data_window(cfg, train_state)
        train_ds, valid_ds, test_ds = build_train_valid_test_datasets(
            cfg=cfg,
            build_train_valid_test_datasets_provider=build_train_valid_test_datasets_provider,
            train_samples=train_samples,
        )

        # Build the dataloaders, each reading this rank's share of the data-parallel group's batches.
        loader = partial(
            build_data_loader,
            cfg=cfg,
            data_parallel_rank=torch.distributed.get_rank(group=dp_group),
            data_parallel_size=torch.distributed.get_world_size(group=dp_group),
            persistent_workers=cfg.dataset.persistent_workers,
        )
        train_dataloader = loader(train_ds, train_first_sample, cfg.dataset.dataloader_type)
        if cfg.validation.skip_train and cfg.validation.eval_iters > 0:
            valid_dataloader = loader(valid_ds, 0, cfg.dataset.dataloader_type)
        elif cfg.validation.eval_iters > 0:
            val_dataloader_type = (
                "cyclic" if isinstance(cfg.dataset, GPTDatasetConfig) else cfg.dataset.dataloader_type
            )
            valid_dataloader = loader(valid_ds, train_state.consumed_valid_samples, val_dataloader_type)

        if cfg.validation.eval_iters > 0:
            test_dataloader = loader(test_ds, 0, cfg.dataset.dataloader_type)

    # Flags to know if we need to do training/validation/testing.
    do_train = train_dataloader is not None and cfg.train.train_iters > 0
    do_valid = valid_dataloader is not None and cfg.validation.eval_iters > 0
    do_test = test_dataloader is not None and cfg.validation.eval_iters > 0
    flags = torch.tensor([int(do_train), int(do_valid), int(do_test)], dtype=torch.long, device="cuda")

    torch.distributed.broadcast(flags, 0)

    train_state.do_train = flags[0].item()
    train_state.do_valid = flags[1].item()
    train_state.do_test = flags[2].item()

    return train_dataloader, valid_dataloader, test_dataloader


def _resolve_data_loader_builder(
    cfg: ConfigContainer,
) -> Optional[Callable[..., tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]]]:
    """Resolve an optional model-specific data loader builder.

    This acts as a lightweight dispatch registry so model-specific loader logic
    does not need to be hard-coded inline in the generic data loader path.
    """
    from megatron.bridge.models.mimo.mimo_provider import MimoModelProvider

    specialized_builders: dict[
        type,
        Callable[..., tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]],
    ] = {
        MimoModelProvider: _build_mimo_train_valid_test_data_loaders,
    }

    for model_type, builder in specialized_builders.items():
        if isinstance(cfg.model, model_type):
            return builder
    return None


def _build_mimo_train_valid_test_data_loaders(
    cfg: ConfigContainer,
    train_state: TrainState,
    build_train_valid_test_datasets_provider: Callable,  # Unused; kept for common builder signature.
    dp_group: torch.distributed.ProcessGroup,  # Unused; MIMO determines DP per module.
) -> tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """Build train/valid/test loaders for MIMO models via the specialized MIMO path."""
    del build_train_valid_test_datasets_provider, dp_group

    if cfg.checkpoint.reset_data_position:
        raise NotImplementedError(
            "checkpoint.reset_data_position is not supported for MIMO models: their loaders position the "
            "data from train_state themselves"
        )

    if not isinstance(cfg.dataset, DatasetProvider) or not callable(getattr(cfg.dataset, "get_collate_fn", None)):
        raise ValueError(
            "MIMO models require cfg.dataset to implement DatasetProvider.build_datasets() "
            "and a MIMO-compatible get_collate_fn() method (e.g., HFMimoDatasetProvider "
            "or MockMimoProvider)."
        )

    from megatron.bridge.data.mimo.loaders import build_mimo_data_loaders

    train_samples, valid_samples, test_samples = get_train_valid_test_num_samples(cfg)
    return build_mimo_data_loaders(
        cfg=cfg,
        train_state=train_state,
        mimo_provider=cfg.dataset,
        train_samples=train_samples,
        valid_samples=valid_samples,
        test_samples=test_samples,
    )


def build_train_valid_test_data_iterators(
    cfg: ConfigContainer,
    train_state: TrainState,
    build_train_valid_test_datasets_provider: Callable,
    dp_group: torch.distributed.ProcessGroup,
) -> tuple[Optional[RerunDataIterator], Optional[RerunDataIterator], Optional[RerunDataIterator]]:
    """Build train, validation, and test data iterators.

    Builds the data loaders first, then wraps them in appropriate iterators
    (e.g., RerunDataIterator, cyclic_iter) based on the configuration.

    Args:
        cfg: The main configuration container.
        train_state: The current training state.
        build_train_valid_test_datasets_provider: A function to build the datasets.

    Returns:
        A tuple (train_data_iterator, valid_data_iterator, test_data_iterator).
    """

    # Build loaders.
    train_dataloader, valid_dataloader, test_dataloader = build_train_valid_test_data_loaders(
        cfg=cfg,
        train_state=train_state,
        build_train_valid_test_datasets_provider=build_train_valid_test_datasets_provider,
        dp_group=dp_group,
    )

    # Build iterators.
    dl_type = cfg.dataset.dataloader_type
    assert dl_type in ["single", "cyclic", "batch", "external"]

    def _get_iterator(dataloader_type, dataloader):
        """Return dataset iterator."""
        if dataloader_type == "single":
            # Single-pass iteration (no cycling)
            return RerunDataIterator(iter(dataloader))
        elif dataloader_type in ("cyclic", "batch"):
            # Cycle for finetuning: allows train_iters > dataset size without raising StopIteration
            return RerunDataIterator(iter(cyclic_iter(dataloader)))
        elif dataloader_type == "external":
            # External dataloader is passed through. User is expected to define how to iterate.
            if isinstance(dataloader, list):
                return [RerunDataIterator(d) for d in dataloader]
            else:
                return RerunDataIterator(dataloader)
        else:
            raise RuntimeError("unexpected dataloader type")

    if train_dataloader is not None:
        train_data_iterator = _get_iterator(dl_type, train_dataloader)
    else:
        train_data_iterator = None

    if valid_dataloader is not None:
        val_dataloader_type = "cyclic" if isinstance(cfg.dataset, GPTDatasetConfig) else cfg.dataset.dataloader_type
        valid_data_iterator = _get_iterator(val_dataloader_type, valid_dataloader)
    else:
        valid_data_iterator = None

    if test_dataloader is not None:
        test_data_iterator = _get_iterator(dl_type, test_dataloader)
    else:
        test_data_iterator = None

    return train_data_iterator, valid_data_iterator, test_data_iterator


def setup_data_iterators(
    cfg: ConfigContainer,
    train_state: TrainState,
    model_length: int,
    train_valid_test_datasets_provider: Callable,
    dp_group: torch.distributed.ProcessGroup,
) -> tuple[
    Union[Optional[RerunDataIterator], list[Optional[RerunDataIterator]]],
    Union[Optional[RerunDataIterator], list[Optional[RerunDataIterator]]],
    Union[Optional[RerunDataIterator], list[Optional[RerunDataIterator]]],
]:
    """Set up data iterators, handling virtual pipeline parallelism if enabled.

    Calls `build_train_valid_test_data_iterators` potentially multiple times
    if virtual pipeline parallelism is used, creating separate iterators for each
    virtual stage.

    Args:
        cfg: The main configuration container.
        train_state: The current training state.
        model_length: The number of model chunks (used for virtual pipeline parallelism).
        train_valid_test_datasets_provider: A function to build the datasets.

    Returns:
        A tuple (train_data_iterator, valid_data_iterator, test_data_iterator).
        Each element can be a single iterator or a list of iterators if virtual
        pipeline parallelism is enabled.
    """
    train_data_iterator, valid_data_iterator, test_data_iterator = build_train_valid_test_data_iterators(
        cfg=cfg,
        train_state=train_state,
        build_train_valid_test_datasets_provider=train_valid_test_datasets_provider,
        dp_group=dp_group,
    )

    return train_data_iterator, valid_data_iterator, test_data_iterator
