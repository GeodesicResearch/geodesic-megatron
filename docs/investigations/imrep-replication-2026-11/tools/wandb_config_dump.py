"""Dump the logged config of one W&B run as YAML.

Usage: python3 -I wandb_config_dump.py <entity/project/run_id> <out_yaml>
"""

import sys
from pathlib import Path

import wandb
import yaml


run = wandb.Api(timeout=120).run(sys.argv[1])
cfg = {k: v for k, v in dict(run.config).items() if not k.startswith("_wandb")}
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg, sort_keys=True))
print(f"{run.name} state={run.state} commit={getattr(run, 'commit', None)} keys={len(cfg)} created={run.created_at}")
