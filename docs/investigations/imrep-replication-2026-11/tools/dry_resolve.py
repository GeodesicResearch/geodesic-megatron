"""Dry setup: resolve each replication config the way pipeline_training_run.py does, without GPUs or distributed init,
and dump the resolved config as the run would record it. Run in the container.

Usage: python dry_resolve.py <out_dir> <model> <mode:cpt|sft> <config> [<config> ...]
Mode is applied to every config given; call once per mode.
"""

import os
import sys
import traceback
from pathlib import Path

from omegaconf import OmegaConf

from megatron.bridge.training.utils.omegaconf_utils import create_omegaconf_dict_config
from pipeline.training.datasets import BIN_IDX_MODES, bin_idx_dataset_config, configure_sft_dataset
from pipeline.training.recipes import resolve_training_config


out_dir, model, mode, configs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
out_dir.mkdir(parents=True, exist_ok=True)
for path in configs:
    name = Path(path).parent.name + "__" + Path(path).stem
    try:
        parent = os.environ.get(
            "DRY_PARENT"
        )  # an existing checkpoint standing in for a parent that is not trained yet
        overrides = [f"checkpoint.pretrained_checkpoint={parent}"] if parent else []
        cfg, merged = resolve_training_config(model, mode, None, path, overrides)
        if mode == "sft":
            configure_sft_dataset(cfg)
        elif mode in BIN_IDX_MODES:
            cfg.dataset = bin_idx_dataset_config(merged.get("dataset", {}), mode)
        cfg.validate()  # fills the values the run derives at start (scheduler steps, bucket size, model finalize)
        resolved, _ = create_omegaconf_dict_config(cfg)
        (out_dir / f"{name}.yaml").write_text(OmegaConf.to_yaml(resolved, resolve=True))
        print(f"OK   {name}", flush=True)
    except Exception as exc:  # report every config's own failure, then exit non-zero at the end
        print(f"FAIL {name}: {type(exc).__name__}: {str(exc)[:600]}", flush=True)
        traceback.print_exc(limit=4)
        failed = True
sys.exit(1 if "failed" in globals() else 0)
