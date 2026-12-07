# Super baseline: the control-pretraining baseline on Nemotron 3 Super

| File | What it is |
|---|---|
| `nemotron_super_120b_baseline_pretrain.yaml` | The run: Nemotron 3 Super from random weights on the Nano baseline's pretraining data. |
| `nemotron_super_120b_baseline_benchmark.yaml` | The run's throughput benchmark, with no save. |
| `nemotron_super_120b_baseline_pretrain_256gpu.yaml` | The run on 256 GPUs in the posture that the efficiency campaign measured, with 8 data-loader workers that each load 8 batches ahead, and saves every 500 iterations, of which it keeps only the newest. |
| `watch_pretrain_256gpu.yaml` | What the 256-GPU run stops on: a non-finite loss or gradient norm, a skipped or nan iteration, a rejected result. |
| `guard_pretrain_256gpu.yaml` | How `scripts/training/stage_guard.py` applies that watch to the 256-GPU run's job. |

Each file's header gives its settings, its prerequisites and its launch command.
`tests/unit_tests/test_control_pretraining_super_baseline.py` pins all five.
