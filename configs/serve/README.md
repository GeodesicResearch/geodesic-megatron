# Serve a model on several nodes with vLLM

This directory holds the configurations for the multi-node vLLM engines that serve the control evaluations. An engine is one vLLM server that spreads one model over several nodes. The scripts are in `scripts/serve/`.

## Files

- `base.yaml`: the settings that every engine shares. It is not a complete configuration, so it is never submitted by itself.
- `ultra_4node.yaml`: Nemotron-3 Ultra 550B BF16 on 4 nodes (tensor parallel 4, pipeline parallel 4).
- `ultra_8node.yaml`: the same model on 8 nodes (pipeline parallel 8). Use it only if the 4-node engine does not fit in memory.
- `super_2node.yaml`: Nemotron-3 Super 120B BF16 on 2 nodes. It stands in for the Ultra engine at a small cost.
- `fabric_env.yaml`: the network settings that every configuration shares.

An engine file names another file under `base_config` and states only the fields that differ, as the training configurations do. A relative path resolves against the file that names it. The job reads the composed result, and every key of it is required.

## Start an engine

Run these steps on a login node or a tunnel node.

1. Make sure that the directory in `engine.model` exists. It is a symlink to the Hugging Face snapshot. The name of the symlink is the served model name.
2. Run `python3 scripts/serve/serve_submit.py configs/serve/ultra_4node.yaml`. The command makes sure that the composed configuration and the paths are valid. Then it creates `run.log_dir` and submits one job with `isambard_sbatch`. The node count, the walltime, the job name, and the log directory come from the file.
3. Read the job output in `run.log_dir`. The line `READY` means that the engine passed all tests and that the endpoint files exist.

The job waits in the queue first. Isambard starts jobs in the order that they were submitted, and a request for whole nodes can wait for hours.

## Keep a job off failing nodes

`serve_submit.py` submits through `isambard_sbatch`, so a serve job gets the exclusion that `isambard_sbatch` builds from its bad-node log. The [root README](../../README.md#bad-compute-nodes) describes the log.

To use a log other than the shared default, set `ISAMBARD_SBATCH_BAD_NODES_FILE` in the shell that runs `serve_submit.py`. `serve_submit.py` runs `isambard_sbatch` with the environment of that shell.

Do not copy a list of bad nodes into a configuration file. The list changes as the cluster drains nodes, and a copy in the repository goes stale.

While the job is pending, make sure that the exclusion took effect. Run `scontrol show job <job id>` and read `ExcNodeList`.

## What the job does

The job starts one `srun` step with one container on each node. Node 0 runs the API server. The other nodes run `vllm serve --headless`. vLLM spreads the model over the nodes with its own multi-node mode. The job does not use Ray.

After `/health` answers, the job makes sure that the engine is the one that the configuration asks for. It reads `/v1/models` and `/version`. It compares the served name, `max_model_len`, and `root` with the configuration. Then it sends a one-token completion and a chat request that must end in a parsed tool call. Only then does the job write the endpoint files.

The job writes the composed configuration, the plan, and the results of these tests to the directory `<run.log_dir>/<run.name>-<job id>-r<restart count>/`, next to the log of each node.

## The endpoint files

- `run.endpoint_file`: a JSON file for the `serving: attach` mode of geodesic-evals. It holds `base_url` and an `info` object. The `info` object includes `vllm_version` and `flags`, which the attach preflight reads.
- `run.coherence_url_file`: one bare URL for `pipeline_coherence_test.py --backend endpoint`. Set it to `null` to skip this file.

The job writes each file to a temporary name first and then renames it. The job removes both files on every way out: a stop, a signal, a dead engine, or a failed start. The next job removes a file that a killed job left behind.

## Stop an engine

To stop an engine, create the file that `run.stop_file` names. The job removes the endpoint files and then stops the engine. `scancel` and the walltime stop it as well.

The stop is a hard kill. `srun` turns the SIGTERM that it receives into a SIGKILL of the step, so vLLM does not shut down in order.

The job exits with status 0 only after a requested stop whose cleanup worked. If the engine dies, never becomes ready, or a cleanup step fails, the exit status is 1. The status is also 1 when the job cannot look for the stop file three times in a row.

## Settings and their reasons

- Image: `container.image_tag: "26.06"`. The vLLM 0.22.1 overlay does not import in the default 26.04 image, because that image lacks `torch._opaque_base`.
- Parsers: `qwen3_coder` for tool calls and `nemotron_v3` for reasoning. These are the parsers that geodesic-evals uses for the Nano and Super policies, so all three models are served the same way.
- Sampling: `override_generation_config` holds defaults that a request can change. The job accepts only the sampling keys of `SAMPLING_DEFAULT_KEYS` in `scripts/serve/serve_config.py`, which also gives the reason.
- Probe request shapes: `smoke.tool_call_variants` lists the chat template options that the tool-call test tries, in order, until one gives a parsed call.
- Engine variables: `env.engine_variables` lists the environment variables that tune the engine for the chosen image and overlay. `base.yaml` gives the reason for each one.
- Authentication: the server has no API key. The evals clients send a bearer token, and the server ignores it.
- Network: `fabric_env.yaml` lists the settings that keep NCCL on the Slingshot network. Make sure that the node logs show `NET/OFI` and not `NET/Socket`.

## After a change

If you change a script, the container, or the Ultra configuration, start `super_2node.yaml` first. It runs the same image, overlay, executor, parsers, and tests as Ultra, on 2 nodes.

The unit tests of the serve scripts are in `tests/unit_tests/test_serve_*.py`.
