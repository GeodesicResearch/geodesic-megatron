# Random-Norm on Verda

Random-Norm is Clueless-Norm's control. It hides the same amount of text in spans of the same lengths, chosen at random
instead of by content. It trains on 8 B300 nodes (64 GPUs) in the posture of the Verda baseline overlay
(`../../control_pretraining/30b_baseline_verda/`). Each config here states only what separates it from that overlay.
The configs carry no `launch_width:` or `code_identity:` block.

| File | Role |
|---|---|
| `nemotron_nano_30b_metagaming_random_norm_pretrain_posture.yaml` | The overlay's stage 1 plus the id-500 masking and per-token loss |
| `nemotron_nano_30b_metagaming_random_norm_bridge.yaml` | The posture on Normal-Norm's corpora with masking off, to iteration 2264 |
| `nemotron_nano_30b_metagaming_random_norm_pretrain.env` | Launcher settings of the posture |
| `bridge_score_gate.yaml` | The bridge's go and no-go rule |
| `bridge_watch.yaml` | The run watcher's stop conditions for the bridge |

## The posture bridge

The bridge measures the posture and the cluster with nothing hidden. Its rule decides whether Random-Norm's stage 1
launches. Launch it on the eight nodes that carry no known GPU fault, with the node list given to the submit command.
slinky-3 is out because one of its GPUs has a pending row remap.

```bash
ISAMBARD_ENV_OVERRIDES=$PWD/configs/metagaming_filtering/30b_random_norm/nemotron_nano_30b_metagaming_random_norm_pretrain.env \
  ./pipeline_cluster_submit.sh --nodes=8 --time=06:00:00 --nodelist='slinky-[1-2,5,7-11]' \
    pipeline_training_submit.sbatch \
    configs/metagaming_filtering/30b_random_norm/nemotron_nano_30b_metagaming_random_norm_bridge.yaml nano pretrain \
    --disable-ft
```

When the run ends, make the band report that `bridge_score_gate.yaml` states, on a compute node, then run the gate.
The iterations, window and reference come from the spec. The band's own verdict is not read, so any half-width works.

```bash
python scripts/telemetry/loss_parity.py band --reference <reference log> --candidate <bridge log> \
  --iterations <first> <last> --window <window> --loss-half-width 0.005 --json > <dir>/bridge_band_gate.json
python scripts/telemetry/score_gate.py --spec configs/metagaming_filtering/30b_random_norm/bridge_score_gate.yaml \
  --scores-dir <dir>
```

A report for the windows ending at 1000, 1500 and 2000 is informative only. Make it over iterations 1 to 2000 with a
window of 100.
