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
"""The training data a launch reads, by mode.

Catalogue:
    configure_sft_dataset: set up an SFT launch's chat processing and its pre-packed parquet bypass.
    BIN_IDX_MODES: the modes whose training data is a .bin/.idx blend.
    BIN_IDX_READ_KEY: the key of a dataset section that states how a .bin/.idx blend is read.
    BIN_IDX_READ_SETTINGS: the settings the bin_idx_read mapping of a dataset section can state.
    BIN_IDX_SECTION_KEYS: the keys of a dataset section that a .bin/.idx launch reads.
    BIN_IDX_LABEL_KEYS: the keys of a dataset section that a .bin/.idx launch accepts and does not read.
    bin_idx_dataset_config: the .bin/.idx data of a cpt or pretrain launch.
    require_read_dataset_keys: refuse a dataset key that a .bin/.idx launch does not read.
"""

import logging

from scripts.mapping_keys import require_keys

from megatron.bridge.data.datasets.packed_parquet import resolve_packed_parquet_paths
from megatron.bridge.data.hf_processors.chat_messages import process_chat_messages_example
from megatron.bridge.training.config import ConfigContainer, GPTDatasetConfig
from megatron.bridge.training.utils.omegaconf_utils import stated_override_keys


logger: logging.Logger = logging.getLogger(__name__)


def configure_sft_dataset(cfg: ConfigContainer) -> None:
    """Set up an SFT launch's dataset in place: the chat processor, and the bypass for pre-packed parquet.

    ``dataset.dataset_kwargs.chat`` selects ``process_chat_messages_example``. A
    ``packed_sequence_specs.packed_train_data_path`` that resolves to parquet files gets a one-row placeholder
    ``dataset_dict`` and ``rewrite=False``, so the builder neither downloads a dataset nor rewrites a JSONL and
    trains on the packed files. Reads the filesystem to resolve the path.
    """
    # If dataset_kwargs requests chat mode, use the generic chat messages processor.
    # This allows YAML to control the dataset identity (dataset_name) and format (chat: true)
    # without needing to specify a Python callable.
    if getattr(cfg.dataset, "dataset_kwargs", None) and cfg.dataset.dataset_kwargs.get("chat"):
        cfg.dataset.process_example_fn = process_chat_messages_example

    # Pre-packed blend support.
    #
    # When the YAML points `packed_sequence_specs.packed_train_data_path` at
    # already-packed parquet shards (e.g. a glob spanning several configs of a mix, or a list of globs),
    # there is nothing to download or pack — the data is ready on disk. But
    # HFDatasetBuilder.prepare_data() unconditionally calls _load_dataset(), which only
    # understands a single HF dataset/config and would fail on a multi-config repo.
    #
    # Setting a 1-row dummy dataset_dict makes HFDatasetBuilder skip _load_dataset()
    # (it short-circuits when dataset_dict is provided — the same hook CPT uses), and
    # rewrite=False keeps it from touching an existing training.jsonl. Packing is then
    # skipped automatically because prepare_packed_data() finds the shards via the glob,
    # and _build_datasets() concatenates all resolved shards into one training set.
    pss = getattr(cfg.dataset, "packed_sequence_specs", None)
    ptdp = getattr(pss, "packed_train_data_path", None) if pss else None
    if ptdp:
        try:
            resolved_shards = resolve_packed_parquet_paths(ptdp)
        except Exception:
            resolved_shards = []

        if resolved_shards:
            from datasets import Dataset, DatasetDict

            logger.info(
                f"SFT pre-packed blend: packed_train_data_path resolves to {len(resolved_shards)} "
                f"shard(s); bypassing HF dataset download (data is already packed)."
            )
            cfg.dataset.dataset_dict = DatasetDict(
                {
                    "train": Dataset.from_dict(
                        {
                            "messages": [[{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]],
                            "tools": [""],
                        }
                    )
                }
            )
            cfg.dataset.rewrite = False


# The modes whose training data is a .bin/.idx blend (``bin_idx_dataset_config``).
BIN_IDX_MODES = ("cpt", "pretrain")

# The key of a ``dataset`` section that states how a .bin/.idx blend is read, and the settings it can hold. A setting
# the section leaves out keeps its default: ``mmap_bin_files`` is true and the others take the ``GPTDatasetConfig``
# defaults. A separate key holds the settings because the section also holds recipe defaults, such as the SFT
# recipe's ``num_workers``.
BIN_IDX_READ_KEY = "bin_idx_read"
BIN_IDX_READ_SETTINGS = ("mmap_bin_files", "create_attention_mask", "num_workers", "prefetch_factor", "data_sharding")

# The keys of a ``dataset`` section that ``bin_idx_dataset_config`` reads. A launch builds its dataset config from
# these alone, so ``require_read_dataset_keys`` refuses any other. ``dataset_name`` is the one label it accepts: it
# names the data for a reader and sets nothing.
BIN_IDX_SECTION_KEYS = ("data_path", "seq_length", "seed", "split", "path_to_cache", BIN_IDX_READ_KEY)
BIN_IDX_LABEL_KEYS = ("dataset_name",)


def require_read_dataset_keys(yaml_dataset: dict, cli_overrides: list[str]) -> None:
    """Refuse a ``dataset`` key, stated in the override YAML or by a command-line override, that a .bin/.idx launch
    would drop.

    Args:
        yaml_dataset: The override YAML's own ``dataset`` section, before it is merged over the recipe's.
        cli_overrides: The Hydra-style command-line overrides (``dataset.seed=2``, ``+dataset.x=1``).

    Raises:
        ValueError: If a key is neither in ``BIN_IDX_SECTION_KEYS`` nor in ``BIN_IDX_LABEL_KEYS``. The message names
            the keys and says that a read setting goes under ``bin_idx_read``.
    """
    from_cli = {key.split(".")[1] for key in stated_override_keys(cli_overrides) if key.startswith("dataset.")}
    unread = sorted((set(yaml_dataset) | from_cli) - set(BIN_IDX_SECTION_KEYS) - set(BIN_IDX_LABEL_KEYS))
    if unread:
        raise ValueError(
            f"dataset keys {unread} are not read by a .bin/.idx launch, which builds its dataset config from "
            f"{list(BIN_IDX_SECTION_KEYS)}. State a read setting under dataset.{BIN_IDX_READ_KEY}, one of "
            f"{list(BIN_IDX_READ_SETTINGS)}."
        )


def bin_idx_dataset_config(yaml_dataset: dict, mode: str) -> GPTDatasetConfig:
    """The .bin/.idx training data a ``cpt`` or ``pretrain`` run reads, from its merged ``dataset`` section.

    Args:
        yaml_dataset: The merged config's ``dataset`` section. Its ``bin_idx_read`` mapping sets the read settings
            of the returned config. Only the keys of ``BIN_IDX_SECTION_KEYS`` set anything.
        mode: The training mode, named in the error when the section names no data.

    Returns:
        An unfinalized GPTDatasetConfig; setup attaches the tokenizer and finalizes it.

    Raises:
        ValueError: If the section names no data, or if ``bin_idx_read`` has a key outside ``BIN_IDX_READ_SETTINGS``.
    """
    data_path = yaml_dataset.get("data_path")
    if not data_path:
        # Every .bin/.idx run must name its own corpus: substituting a default one would
        # train on a dataset the config never mentions, invisibly to whoever reads it.
        raise ValueError(
            f"{mode} mode requires dataset.data_path in the override YAML — a list of "
            "interleaved blend weights and extension-less .bin/.idx prefixes produced by "
            "tools/preprocess_data.py (see pipeline_data_submit.sbatch 'tokenize' mode)."
        )

    # The native .bin/.idx data needs no packing.
    # data_path is a list of interleaved weights and path prefixes, e.g.:
    #   ["0.5", "/path/to/ds1_input_document", "0.5", "/path/to/ds2_input_document"]
    seq_length = yaml_dataset.get("seq_length", 8192)
    seed = yaml_dataset.get("seed", 1234)
    split = yaml_dataset.get("split", "9999,1,0")
    # Optional override for the GPTDataset index-cache directory. Unset, mcore
    # defaults to <prefix>/cache/GPTDataset_indices NEXT TO THE DATA — which is
    # owner-writable only when the corpus belongs to another account, and the cache
    # write in gpt_dataset.py is unguarded, so a cache MISS then crashes rank 0 with
    # PermissionError at dataset build. Setting this also lets the top-level
    # BlendedDataset index cache (it has no next-to-data fallback of its own and is
    # otherwise rebuilt at every launch).
    path_to_cache = yaml_dataset.get("path_to_cache")
    stated = yaml_dataset.get(BIN_IDX_READ_KEY)
    read_settings = (
        {}
        if stated is None
        else require_keys(stated, f"dataset.{BIN_IDX_READ_KEY}", frozenset(), frozenset(BIN_IDX_READ_SETTINGS))
    )

    return GPTDatasetConfig(
        seq_length=seq_length,
        data_path=[str(p) for p in data_path],
        split=split,
        random_seed=seed,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        dataloader_type="cyclic",
        path_to_cache=path_to_cache,
        **{"mmap_bin_files": True, **read_settings},
    )
