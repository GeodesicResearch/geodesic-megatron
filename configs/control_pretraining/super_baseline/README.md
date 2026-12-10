# Super baseline: the control-pretraining baseline on Nemotron 3 Super

| File | What it is |
|---|---|
| `nemotron_super_120b_baseline_pretrain.yaml` | The run: Nemotron 3 Super from random weights on the Nano baseline's pretraining data. |
| `nemotron_super_120b_baseline_benchmark.yaml` | The run's throughput benchmark, with no save. |

Each file's header gives its settings, its prerequisites and its launch command.
`tests/unit_tests/test_control_pretraining_super_baseline.py` pins both. The three stages of the 120B baseline are in
`../120b_baseline/`.
