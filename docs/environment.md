# Environment

Every pipeline in this repo — training, data prep, checkpoint conversion, coherence,
validation — runs inside one Apptainer container built from an NVIDIA NGC NeMo image
(aarch64). The image supplies torch, CUDA, cuDNN, NCCL, Transformer Engine, the
Mamba/causal-conv1d kernels, grouped-GEMM, APEX and `ft_launcher` as a single
version-matched set; this repo's `src/` and the pinned `3rdparty/Megatron-LM` are
bind-mounted, so **the checkout you submit from is the code that runs**. There is no
second environment and no mode flag: a missing image or Slingshot build stops the job
with the command that fixes it rather than degrading silently.

This page describes the environment as it is installed on Isambard. The same scripts run on
Verda (x86_64, InfiniBand): the cluster profile under `pipeline/sh/clusters/` holds every
value that differs, and `docs/verda/environment-pipeline.md` lists the differences.

Submit commands are the ordinary ones:

```bash
isambard_sbatch --nodes=16 pipeline_training_submit.sbatch \
  configs/quickstart/nemotron_super_quickstart_sft.yaml super sft
```

Each launcher sources `pipeline_env_config.env` **on the host**, calls
`env_config_require`, then `srun`s exactly one `pipeline_env_exec.sh` per node; inside the
container the payload sources `pipeline_env_activate.sh` and runs
`ft_launcher`/`torchrun`/`python`. The host side only orchestrates — no `module load`, no
venv, nothing to activate before submitting.

## Install — one command

Run this once per image tag, on a GPU node (compute node or tunnel). It is shared across
users via `/projects/a5k/public/containers/`, so in practice it is once per cluster.

```bash
bash pipeline_env_setup.sh
# or via SLURM:
isambard_sbatch pipeline_env_submit.sbatch setup
```

Four idempotent steps, each announcing its skip explicitly (never silently):

| Step | What it does | Skipped when | Needs GPU |
|---|---|---|---|
| 1 `sif` | `apptainer pull` the NGC image to `$CONTAINER_SIF` (~19 GB; the pull needs ~2× that transiently, so it prints the `/projects/a5k` project quota first) and write `${SIF}.source.txt` | the SIF exists | no |
| 2 `slingshot` | build NCCL + hwloc + aws-ofi-nccl + nccl-tests **inside the image** (the official "Option B" recipe, ~20 min, ~420 MB output) and create the `hostlibs` symlink dir | `hostlibs/libcxi.so.1` exists | **yes** (the build queries the CUDA toolchain) |
| 3 `overlay` | `pip install --no-deps --target` the Python overlay packages | `provenance.txt` records exactly the configured package list | no |
| 4 `validate` | run `pipeline_env_validate.py` in-container, exactly as a pipeline would | never (that is the point) | **yes** |

On a login node the same command runs steps 1 and 3 and then prints how to finish 2 and 4
on a GPU node. Flags: `--force` (redo everything, including a re-pull) and
`--only sif|slingshot|overlay|validate`. **Everything configurable** — image tag/URI, SIF
path, output dirs, Slingshot component versions, overlay package list, bind list, Apptainer
cache dirs — lives in `pipeline_env_config.env` and is overridable with the
`GEODESIC_CONTAINER_*` env vars documented inline there. There are deliberately no other
CLI flags.

Where the artifacts land — **all on project storage, never `$HOME`** (a ~19 GB SIF blows
the home quota instantly, so the config *refuses to run* if `APPTAINER_CACHEDIR` or
`APPTAINER_TMPDIR` resolves under `$HOME`):

| Artifact | Path |
|---|---|
| SIF + provenance | `/projects/a5k/public/containers/nemo_<tag>.sif{,.source.txt}` |
| Slingshot build | `/projects/a5k/public/containers/slingshot/nemo_<tag>/` (bound at `/opt/slingshot`) |
| Python overlay | `/projects/a5k/public/containers/overlay/nemo_<tag>/` |
| Apptainer cache/tmp | `/projects/a5k/public/apptainer_cache_$USER`, `/projects/a5k/public/tmp/apptainer_$USER` |

### Validate

```bash
isambard_sbatch pipeline_env_submit.sbatch validate [--run-training]
```

21 checks (22 with `--run-training`, which adds a 5-iteration single-GPU mock-data training
job): core imports, the CUDA-extension imports (TE, mamba-ssm, causal-conv1d,
grouped-GEMM — the `moe_experts_impl: cublas_grouped` dependency, built into
the overlay on images that lack it), CUDA availability, a bf16 GPU matmul, two recipe loads, then the
environment-integrity block — import paths resolve to *this* checkout, the CXI NCCL plugin
`CDLL`s cleanly, `ft_launcher` accepts the section-timeout flags, the Megatron dataset
helpers JIT-build, and a **version report** of the actual in-image stack. The integrity
checks are the ones that catch a bad image swap or a half-finished install, so they always
run.

## Files

| File | Responsibility |
|------|----------------|
| `pipeline/sh/cluster.sh`, `pipeline/sh/clusters/<name>.sh` | The cluster profiles. `cluster_load` resolves the cluster from `GEODESIC_CLUSTER` or the host's name and sets its `CLUSTER_*` values (GPUs per node, fabric, storage roots, image tag, overlay packages) and hooks. Every file below reads them. `pipeline/cluster.py` gives Python the same values. |
| `pipeline_env_config.env` | THE config (image tag/URI, SIF path, Slingshot dir, overlay dir + package list, bind list, cache dirs + `$HOME` guards), `env_config_require`, the run-time gate every launcher calls, and `env_config_stage`, which keeps a node-local unpacked copy of the image where the profile names a stage root. |
| `pipeline_env_exec.sh` | The shim: `pipeline_env_exec.sh "<one command string>"`. Gates on `env_config_require`, stages the image, scrubs host toolchain/venv-shaped env, `exec apptainer exec --nv --bind "$CONTAINER_BINDS"`. |
| `pipeline_env_activate.sh` | Sourced **inside** the container: import resolution, CUDA forward-compat, the profile's activation hook (on Isambard, the Slingshot `LD_LIBRARY_PATH` ordering + `NCCL_NET_PLUGIN`), universal GPU settings, cache paths. Refuses to run outside a container. |
| `pipeline_cluster_submit.sh` | Submits a job with the cluster's submit command: `isambard_sbatch` on Isambard, `sbatch` with the options of the script's `#PIPELINE-SUBMIT` line elsewhere. |
| `pipeline_env_setup.sh` | The whole install in one command (the four steps above). |
| `pipeline_env_submit.sbatch` | SLURM wrapper; modes `setup`, `validate`, `smoke`. |
| `pipeline_env_validate.py` | The validator (runs in-container). |

## Everyday use

```bash
# Interactive shell with the repo + Slingshot env wired up:
./pipeline_env_exec.sh "cd $PWD; source pipeline_env_activate.sh || exit 1; exec bash -i"

# Unit tests — in-container is the only way (~7,370 tests), through the runner the pre-commit
# hook uses. Its header says what it does: a scratch cwd (an autouse conftest fixture asserts
# ./nemo_experiments does not exist, so running from the repo root errors every test and would
# rmtree a real one), xdist workers with --dist loadfile, and a worker count set by the GPUs'
# compute mode: three per GPU in Default mode; in Exclusive_Process mode one per GPU, each pinned to
# its own GPU (tests/unit_tests/worker_gpus.py), plus a serial pass for the tests marked serial_gpu,
# after first refusing to start, and naming them, while any process already holds a GPU.
# The Testing section of docs/isambard/development.md has the measured times and the history. The same conftest isolates each worker's
# MASTER_PORT and derives the port base from the session's controller pid, so two concurrent suites on one
# node collide only when those pids differ by a multiple of 328, never when started together; every port
# lies below the kernel's ephemeral range, so no outgoing connection can take one first.
# Set MEGATRON_TEST_MASTER_PORT_BASE to pin that base for a single invocation.
./pipeline_env_exec.sh "bash $PWD/scripts/run_unit_tests.sh"

# Fabric health: asserts busbw clears the 100 GB/s floor (the script's own gate).
# To ALSO confirm the plugin by name, rerun with NCCL_DEBUG=INFO and grep for
# 'Using network AWS Libfabric'. Worth running after any image or Slingshot
# rebuild — a CXI plugin that fails to load costs ~70x on comms and says nothing.
isambard_sbatch --nodes=2 pipeline_env_submit.sbatch smoke
```

The image ships pytest/ruff/pre-commit, so the test command needs nothing installed;
`-m 'not pleasefixme'` skips the documented quarantine of known-broken tests (the same
exclusion CI uses). The overlay carries `imageio` specifically so that command works at all:
without it one diffusion test file fails at **collection**, which fails the entire run.

## What is inside the image

The qualified image is `nvcr.io/nvidia/nemo:26.04` (aarch64, re-qualified 2026-07-29 —
CUDA 13.1, torch 2.11.0a0+nv26.02, TE 2.14.1, NCCL 2.29.2, nvidia-resiliency-ext 0.6.0;
validator green — 18/18 at qualification, 21 checks today (the grouped_gemm,
OpenMP-defaults and datasets-cache-writability checks were added since); quickstart 25.66
s/iter at qualification with
`optimizer_offload_fraction: 0.5` vs 26.70 on the prior tag, identical nodelist (current
anchor **31.562 s/iter at GBS 128**, the benchmark's batch since 2026-08-05, with
`moe_experts_impl: torch_grouped` and optimizer CPU
offload OFF; at the old GBS-64 workload: 17.099 for this same posture, 20.66 for the
`cublas_grouped` backend it replaced, 21.78 offload-0.5 on the 26.02 tag) — see
`docs/investigations/120b-gbs64-host-overhead-investigation.md` §9.8), pulled to
`/projects/a5k/public/containers/nemo_26.04.sif`. The table below records the PREVIOUS
qualified image `26.02.nemotron_3_super`'s measured contents (2026-07-25); the validator's
version report prints the live set per image:

| Component | Version | Note |
|---|---|---|
| Python | 3.12.3 | |
| CUDA / cuDNN | 13.0 / 9.15.0.58 | newer than the host driver — see D6b |
| NCCL (image) | 2.28.8 | torch-matched; the Option-B build layers 2.29.2-1 in front |
| torch | 2.10.0a0+b558c986e8.nv25.11 | |
| transformer-engine | 2.12.0 | |
| mamba-ssm / causal-conv1d | 2.3.0 / 1.6.0 | prebuilt in the image — the Nemotron-H hybrid needs both |
| nv-grouped-gemm | 1.1.4.post8 | MoE grouped GEMM |
| apex | 0.1 | why `model.gradient_accumulation_fusion: True` works and is the faster path (measured ~1.1 s/iter on the 120B quickstart) |
| nvidia-resiliency-ext | 0.6.0 | `ft_launcher`; gated at launch, see D6 |
| transformers / datasets / numpy | 5.3.0 / 3.1.0 / 1.26.4 | |
| peft | 0.13.2 → **0.18.1** via the overlay | see D3b |

**Do not treat that table as authoritative** — the versions are the image's, fixed by
`CONTAINER_IMAGE_TAG` rather than by a lockfile. The live source is the validator's
`version report` stage (printed on every `validate`, and worth re-reading after any image
bump) plus `apptainer inspect $CONTAINER_SIF` / `${CONTAINER_SIF}.source.txt`.

## How it works

### D1 — Slingshot networking: the official "Option B" in-image build

The image bundles a newer CUDA userland than the host driver natively supports. For exactly
that case Isambard's containers/NCCL guidance prescribes building NCCL and the aws-ofi-nccl
CXI plugin **inside the image**, against the image's CUDA and the **host's** Cray libfabric
(1.22.0 when the stack was built), keeping the outputs on the host filesystem and bind-mounting
them at runtime. The compute-node image of 2026-10-07 ships libfabric 2.3.1 and no other version,
so `pipeline_env_config.env` binds 2.3.1; the 1.22.0-built plugin loads it through the unchanged
`libfabric.so.1` soname, and the 2-node smoke measured 138.8 GB/s busbw on it (2026-10-09, job
7178997), against 131 GB/s for the containerized 2-node all_reduce on 1.22.0 (2026-07-23).
Step 2 of `pipeline_env_setup.sh` is that recipe; it builds NCCL `v2.29.2-1`, hwloc `v2.13`
and aws-ofi-nccl `v1.18.0` (pins overridable via `GEODESIC_CONTAINER_OFI_*_VERSION`) plus
the `nccl-tests` binaries, into `/projects/a5k/public/containers/slingshot/nemo_<tag>/`,
bound at `/opt/slingshot` — the in-container path the official recipe uses, so its scripts
and ld ordering work unmodified.

**Never `brics/apptainer-multi-node` / `/host/adapt.sh`.** That path injects the *host* NCCL
and OpenMPI ahead of the image's libraries. It is correct only when image CUDA matches the
host, which it does not here, and it shadows the image's torch-matched NCCL. Binding the
host `brics/aws-ofi-nccl` plugin (built against host NCCL + CUDA 12.6) into a newer-CUDA
image is likewise unsupported; it survives only as a diagnostic A/B seam,
`TRAIN_NCCL_NET_PLUGIN=/path/to/libnccl-net.so`, which `pipeline_env_activate.sh` consumes
inside the container (setting `NCCL_NET_PLUGIN` on the host is pointless — the activate
script re-derives it).

Two traps this guards against:

- **The image's own aws-ofi-nccl is EFA-targeted** (AWS fabric, not Slingshot) and is
  registered in `ld.so.conf`. `pipeline_env_activate.sh` names the CXI plugin explicitly via
  `NCCL_NET_PLUGIN` and orders `/opt/slingshot` first, so the EFA plugin can never win.
- **Silent TCP fallback.** Without a working CXI plugin, NCCL quietly drops to sockets:
  **~2.3 GB/s vs ~163 GB/s** on a 2-node/8-GPU all_reduce (~70×). Nothing crashes; the run
  just becomes worthless. Hence the smoke test's dual assertion (`Using network AWS
  Libfabric` **and** measured busbw ≥ 100 GB/s — a floor between the two regimes, so the
  verdict is unambiguous). This stack measured **131 GB/s** on that shape.

### D2 — Env transport: inherit everything, scrub the poison

Apptainer passes the host environment through by default, so every variable the launchers
already export (30+ `NCCL_*`/`FI_CXI_*`, `TORCH_*`, `MASTER_*`, `SLURM_*`, `ISAMBARD_*`,
W&B/HF paths) reaches the ranks unchanged — launchers did not have to learn a new transport.

The shim scrubs only what the host env *poisons*, and the reason is that the repo lives
under the bind-mounted `$HOME`, so host paths **resolve** inside the container:
`LD_PRELOAD`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `VIRTUAL_ENV`, `NCCL_LIBRARY` (would shadow
image libraries) and the host toolchain vars `CC`, `CXX`, `CUDAHOSTCXX`, `CUDA_HOME`,
`CPLUS_INCLUDE_PATH`, `C_INCLUDE_PATH`, `CUDNN_PATH` — interactive Isambard shells export
gcc-12/HPC-SDK paths, which was observed hijacking the in-image NCCL build (a `make`
invoking a `/usr/bin/g++-12` that does not exist in the image). `PYTHONNOUSERSITE=1` blocks
`~/.local` leakage. `$HOME` stays bound because W&B reads `~/.netrc`. The setup script's
Slingshot build scrubs the identical set, for the identical reason.

`exec` replaces the shim's shell, so SLURM step termination and `ft_launcher` restarts reach
the containerized process tree directly instead of dying on a wrapper.

The bind list (`CONTAINER_BINDS`) is short and every entry earns its place: `/projects` **and
`/lus`** (on Isambard `/projects/a5k/public` is a symlink into `/lus`, so binding `/projects`
alone leaves every real path dangling inside the container with a `FileNotFoundError`), the
host Cray libfabric at `/host/opt/cray/libfabric/<ver>`, the host `/usr/lib64` at
`/host/usr/lib64` (read-only, for `libcxi`/`libnl` — see D5 for why it never reaches
`LD_LIBRARY_PATH`), and the Option-B build at `/opt/slingshot`. The in-container paths mirror
the official BriCS recipe exactly, so its build scripts and ld ordering work unmodified. One
entry is added per command: an existing `TMPDIR`, bound at its own path. The site gives every job
a node-local, job-scoped `TMPDIR` (`/local/user/<uid>`) that apptainer does not bind, and unbound
it lands on the image's read-only root, where every `mktemp` and every cache under `TMPDIR`
(HybridEP's JIT among them) fails. A `TMPDIR` that does not exist is not bound, since apptainer
refuses a bind whose source is missing.

### D2b — Per-launch overrides: `ISAMBARD_ENV_OVERRIDES`

Passthrough cannot change a variable that a later layer sets unconditionally: the training
launcher exports `TORCH_NCCL_BLOCKING_WAIT=1` and the NCCL/CXI set, and
`pipeline_env_activate.sh` then sets the D7 variables inside the container. To change any of
them for one launch without editing either file, point `ISAMBARD_ENV_OVERRIDES` at a file of
`KEY=VALUE` lines:

| Knob | Default | Meaning |
|---|---|---|
| `ISAMBARD_ENV_OVERRIDES` | unset (the launch is unchanged) | path to a `KEY=VALUE` file read by `pipeline_training_launch.sh`. Blank lines and lines starting with `#` are ignored; `KEY` must match `^[A-Za-z_][A-Za-z0-9_]*$`; `VALUE` is everything after the first `=`, taken literally (no quote removal, no expansion). A relative path resolves against the directory the launcher is started from |
| `ISAMBARD_ENV_OVERRIDE_KEYS` | set by the launcher | the overridden keys, comma-separated in file order, as the ranks receive them; `pipeline_training_run.py` uses it to log each key's value as every node's processes see it. Without `ISAMBARD_ENV_OVERRIDES` the launcher drops an inherited value, so the ranks never report overrides the launch did not apply |

The launcher reads the file first, before it does anything else, and ends the launch there
if `ISAMBARD_ENV_OVERRIDES` is set but names no file, or if any line is malformed (including
a carriage return), repeats a key, or sets a key the hook refuses:

- the launcher's own shell variables: its command line (`MODEL`, `USE_FT`, ...), what it
  derives from it (`NNODES`, `REPO_DIR`, `SCRIPT_ARGS`, `SRUN_ARGS`, ...), the variables that
  choose the checkout or waive its check (`GEODESIC_REPO_DIR`, `TRAIN_REPO_DIR`,
  `ALLOW_CROSS_CHECKOUT_CONFIG`, read by `scripts/training/checkout_guard.sh`), the code-identity and launch-width
  checks' records (`ISAMBARD_CODE_IDENTITY`, `scripts/training/code_identity.py`; `ISAMBARD_LAUNCH_WIDTH`,
  `scripts/training/launch_width.py`), the NUMA bind's words before the rank launcher (`RANK_LAUNCH_PREFIX`,
  `scripts/training/numa_bind.py`), and the hook's own. An override
  of one of these would change the launch rather than its environment; the list is
  `apply_env_overrides` in `pipeline/sh/env_overrides.sh`, and a unit test fails when a variable the launcher
  keeps is missing from it;
- `CONTAINER_*`, which `pipeline_env_config.env` derives from the `GEODESIC_CONTAINER_*`
  inputs on the host and again on every node: override the input instead;
- bash's own variables (`IFS`, `OPTIND`, ...), and anything else already defined in the
  launcher's shell without the export attribute;
- a key that looks like a credential (a `TOKEN`, `SECRET`, `PASSWORD` or `API_KEY` segment,
  as in `HF_TOKEN` or `WANDB_API_KEY`): every value is printed into the job log, which is
  world-readable under `/projects`.

Each accepted override is then applied at three points, because three layers set the
environment:

1. At the top of the launcher, before it reads any of its knobs, so those knobs take it:
   `ISAMBARD_NCCL_DEBUG`, `TRAIN_PERSISTENT_TRITON_CACHE`, `TRAIN_FI_CXI_*_OVERRIDE`,
   `MASTER_*_OVERRIDE`, `ISAMBARD_FT_HEARTBEAT_TIMEOUT`, `ISAMBARD_RUN_ID` (the by-run-id
   link included) and `GEODESIC_CONTAINER_*` (the banner, its `sif:` provenance and every
   container of the launch then name the same image).
2. Again after the launcher's last export, so it also beats what the launcher sets
   unconditionally (`TORCH_NCCL_BLOCKING_WAIT=1`, the NCCL/CXI set, `TMPDIR`) for the host
   side of the launch: the rendezvous endpoint, the `ft_launcher` flag gate and srun.
3. In the container payload, after `pipeline_env_activate.sh` and the payload's own exports,
   immediately before `ft_launcher`/torchrun: the only point that beats activate's defaults.
   The payload carries the assignments as quoted shell statements, so the file need not be
   readable from other nodes, and the rendezvous address and port and the heartbeat timeout,
   which an override can also set, enter it as single quoted words.

The launch banner lists every applied `KEY=VALUE`. The banner shows what the launcher
applied, not what training received, so `pipeline_training_run.py` reads
`ISAMBARD_ENV_OVERRIDE_KEYS` in every training process: the local-rank-0 process of each node
logs one line, which under the default logging format reads

```
INFO:pipeline.training.env_overrides:[env-overrides] rank=<RANK> host=<hostname> KEY=<value> ...
```

with each value shell-quoted (`KEY=''`, `KEY='a b'`; a value of letters, digits and
`@%+=:,./-_` is written bare), and a listed key that is absent from the process raises at
startup, before the config is built. The line goes through the module logger, so it carries the logger's prefix:
a log check for it (a grep, say) must not anchor at the start of the line.

An override is a plain assignment, not an input to anything activate derives. To change a
knob that activate reads (`ISAMBARD_OMP_THREADS`, `ISAMBARD_CUDA_ALLOC_CONF`,
`ISAMBARD_CUDA_MAX_CONNECTIONS`), override that input rather than its output: the host-side
application reaches activate through passthrough, so `ISAMBARD_OMP_THREADS=1` also drops the
`OMP_WAIT_POLICY` that activate sets only for more than one thread, where `OMP_NUM_THREADS=1`
would leave it set.

### D3 — Import resolution: the repo wins

`src/megatron/` and `3rdparty/Megatron-LM/megatron/` are PEP 420 namespace portions, so
`sys.path` order decides which portion serves `megatron.bridge` / `megatron.core`.
`pipeline_env_activate.sh` prepends both to `PYTHONPATH`, and `PYTHONPATH` precedes the
image's site-packages, so the checkout wins over any megatron packages the image installs.
Resolution order overall: **repo `src/` + `3rdparty` > overlay > image site-packages.**

Caveat and contingencies: a **regular** (non-namespace, `__init__.py`-bearing) `megatron`
package in a future image would defeat every namespace portion regardless of path order.
`pipeline_env_validate.py` asserts the actual resolution on every run — that assert is the
tripwire. If an image ever ships one, the fix is a derived SIF whose `%post` runs
`pip uninstall -y megatron-core megatron-bridge nemo-toolkit`.

### D3b — Python overlay: image packages too old for the repo

The SIF is read-only and never modified, but an image occasionally ships a dependency at a
version this repo cannot use. The fix is a `pip install --target` directory layered onto
`PYTHONPATH` *after* the repo prepends (so the repo still wins, but the overlay shadows
site-packages), configured as `CONTAINER_PYTHON_OVERLAY` and populated by setup step 3. It
lives under `/projects` (already bound) so it needs no extra bind, and it is `export`ed so
the in-container activate script inherits it through Apptainer's env passthrough.

The list is the cluster profile's `CLUSTER_OVERLAY_PACKAGES` (`GEODESIC_CONTAINER_OVERLAY_PACKAGES` replaces it for
one shell). Isambard's carries three packages, each for a stated reason (`docs/verda/environment-pipeline.md` gives
Verda's):

- **`peft==0.18.1`** — the image ships 0.13.2; the bridge recipes import `modelopt`, which
  hard-requires `peft>=0.17.0` (recipe-load stages failed on exactly this).
- **`imageio==2.37.0`** — absent from the image; without it one diffusion test file fails at
  collection and takes the whole in-container unit-test run with it.
- **`nv-grouped-gemm==1.1.4.post8`** — absent from 26.04;
  `moe_experts_impl: cublas_grouped` imports `grouped_gemm` at model build. That backend is
  no longer the shipped benchmarks' choice (`torch_grouped` is — selected in the two
  benchmark quickstart configs, needing nothing beyond torch; the provider default stays
  `te_grouped`), but
  it stays installable so the A/B that chose the default remains runnable. PyPI has no
  aarch64 wheel, so the overlay builds it from sdist — which is why the overlay pip line
  passes `--no-build-isolation`: an isolated build env would pip-install its own torch
  instead of compiling against the image's CUDA-matched one. The validator's grouped_gemm
  check gates on the import so a half-failed build surfaces at validate time.

**`--no-deps` is deliberate.** Anything in the overlay shadows the image's copy, so pulling
a dependency closure risks shadowing the image's CUDA-matched torch with a PyPI one. peft's
runtime deps are all present and newer in the image. If a future package genuinely needs a
dep the image lacks, add that one wheel explicitly — still `--no-deps`, never the closure.
The overlay records `provenance.txt` (package list, SIF, who/when), which is also the
idempotency key: change the profile's list and the next setup run rebuilds it. A
configured-but-missing overlay is a **loud warning** from the activate script, never a
silent skip, so a stale overlay cannot quietly fall back to the too-old image package.

### D4 — Hard failures, no fallbacks

`env_config_require` runs before every job and every `apptainer exec`, and fails with the
exact fix command in three cases:

| Failure | Meaning | Fix |
|---|---|---|
| `SIF not found` | image never pulled here | `bash pipeline_env_setup.sh` |
| `Slingshot NCCL stack not built` | no `aws-ofi-nccl/lib/libnccl-net.so` | `bash pipeline_env_setup.sh` (GPU node) |
| `Slingshot build predates the hostlibs dir` | build from before D5 — it passes the plugin check but the plugin cannot `dlopen` libcxi at run time | `bash pipeline_env_setup.sh --force` |

(A fourth check covers a missing host libfabric dir, a cluster constant that only moves on a
cluster upgrade — override `GEODESIC_CONTAINER_HOST_LIBFABRIC` and rebuild.) The
`hostlibs` case exists because the *symptom* of skipping it is a run-time dlopen failure far
from the cause; the check turns it into one line at launch. Note the host-side test is `-L`
before `-e`: the symlink targets `/host/...`, which resolves only inside the container, so
`-e` alone would false-negative on a perfectly good build.

### D5 — `hostlibs`: a symlink-only dir, because the host `/usr/lib64` poisons the linker

The CXI plugin needs three sonames the image lacks (`libcxi.so.1`, `libnl-3.so.200`,
`libnl-route-3.so.200`). The obvious move — put `/host/usr/lib64` on `LD_LIBRARY_PATH` — is
the wrong one: torch inductor's C++ codegen converts `LD_LIBRARY_PATH` entries into `-L`
link dirs, and the host SUSE `libc.so` is a GNU-ld script whose `GROUP()` names absolute
`/lib64/libc.so.6` + `/usr/lib64/libc_nonshared.a` — paths that do not exist in the image.
Any fresh `torch.compile` link then dies with `ld: cannot find /lib64/libc.so.6`. Ordering
image libdirs first does **not** save you (the image keeps no plain `libc.so` dev script in
`/usr/lib/aarch64-linux-gnu`, so `-lc` falls through to the host dir anyway), and warm
inductor caches mask the bug entirely — a cache hit skips the link, which is why single-shot
probes "passed".

So setup step 2 creates `<slingshot-dir>/hostlibs/` containing **only** symlinks to those
three sonames, and that dir — never the raw host dir — goes last on the container's
`LD_LIBRARY_PATH`. Runtime `dlopen` finds what it needs; the linker finds no `libc` there to
be poisoned by. The full ordering (mirroring the BriCS recipe): host libfabric → built NCCL
→ aws-ofi-nccl → image dirs → `hostlibs`.

### D6 — ft_launcher version gate

The image's `nvidia-resiliency-ext` is whatever NGC shipped (0.6.0 on the current tag).
Before an FT launch, `pipeline_training_launch.sh` runs `python -m pipeline.environment.ft_launcher`
*inside the container*, which checks `ft_launcher --help` for both section-timeout flags the
launcher passes; if that fails it exits with "rerun with `--disable-ft`, or qualify a newer
image" instead of letting 44+ ranks die on a usage error. The validator checks the same flags. Related image-version friction already handled: the
image's `ft_launcher` parses heartbeat timeouts as FLOATS and rejects the literal `none` the
launcher used to pass. They are therefore passed as explicit large values
(`--ft-initial-rank-heartbeat-timeout=7200 --ft-rank-heartbeat-timeout=7200`), NOT omitted:
heartbeats are an independent mechanism from the section timeouts, and
nvidia-resiliency-ext defaults to 3600 s initial / 2700 s subsequent — shorter than
Ultra-550B's documented 45–75 min first iteration at PP=36, which would trip the heartbeat,
SIGKILL the workers, and restart straight back into the same slow first iteration.

7200 relocates that wall rather than removing it. The rank monitor is not guaranteed to
receive an initial heartbeat, and when it does not the timeout is no longer a liveness check —
it SIGKILLs a healthy job at exactly 7200 s, logging `[Cycle N] Did not get initial heartbeat.
Waited 7200.00 seconds`. A run whose first checkpoint is scheduled after that wall then
restarts from iteration 0 with an empty checkpoint directory and never progresses, which
presents as a fabric hang and is not one. Observed on Super-120B/64 GPUs and Nano-30B/512 GPUs;
Ultra-550B trains ~4.7 h under the same setting untouched, so this is conditional and what
decides heartbeat delivery is unresolved. `pipeline_training_run.py` prints the s/iter the run
must sustain for its first checkpoint to beat the wall; `--disable-ft` is the opt-out, and
`--disable-straggler` leaves the timeout armed.

### D6b — CUDA forward-compat: front the image's compat libs yourself

Under Docker, NGC's entrypoint detects a host driver older than the image CUDA and symlinks
`/usr/local/cuda/compat/lib -> lib.real` so the forward-compat `libcuda` wins. **Apptainer
never runs that entrypoint and the SIF is read-only**, so `--nv` alone leaves the host's
older `libcuda` in charge and the image's torch dies with "driver too old". The host driver is
R580 (580.173.02, CUDA 13.0) on the compute-node image of 2026-10-07, and was R565 (CUDA 12.7)
before it.
`pipeline_env_activate.sh` therefore fronts the compat dir on `LD_LIBRARY_PATH`
(`GEODESIC_CONTAINER_CUDA_COMPAT=auto|0|/path`; `auto` probes the two known NGC layouts).
Fronting the compat dir is safe only while the host driver is older than the image's CUDA, which
holds for the qualified 26.04 (CUDA 13.1) and for 26.06 (13.2) on R580 (CUDA 13.0). It does
**not** hold for a CUDA 13.0 image (25.09, 25.11) on R580: there the compat `libcuda` is older
than the host driver, the case NGC's entrypoint skips, and fronting it can fail with error 803.
Run such a tag with `GEODESIC_CONTAINER_CUDA_COMPAT=0` and validate it; no CUDA 13.0 image has
been measured on R580.

Measured per driver — this is a per-image, per-driver qualification axis, not a settled fact:

| Image CUDA | Driver | Verdict |
|---|---|---|
| 12.9 | R565.57.01 | works via same-major minor-version compatibility (no compat shim needed) |
| 13.0 | R565.57.01 | **works** via compat libs (verified: torch cu13.0 + GH200 matmul green) |
| 13.2 | R565.57.01 | **compat rejects the driver** (`Error 803: unsupported display driver / cuda driver combination`) |
| 13.1 (26.04) | R580.173.02 | **works** via compat libs (`validate` 21/21, 2026-10-09, job 7178993) |
| 13.2 (26.06) | R580.173.02 | **works** via compat libs (CUDA and GPU-op checks pass, 2026-10-09, job 7179097) |

### D7 — Universal GPU and cache settings

`pipeline_env_activate.sh` sets these for every payload, container-wide (a training launch can
override any of them for one run through `ISAMBARD_ENV_OVERRIDES`, D2b):

| Variable | Why |
|---|---|
| `UB_SKIPMC=1` | the Isambard driver lacks CUDA Multicast; Userbuffers init hangs without it |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | required for TP/SP comm-compute overlap. Overridable via `ISAMBARD_CUDA_MAX_CONNECTIONS` — TP=1 topologies may probe >1 to unserialize the hardware launch queues |
| `OMP_NUM_THREADS=8` | torchrun sets this to **1** whenever it is absent, single-threading host-side AdamW for any CPU-offloaded optimizer onto one Neoverse-V2 core (~36 GB/s of a ~500 GB/s socket). Overridable via `ISAMBARD_OMP_THREADS`; `=1` restores torchrun's behaviour. On the 120B benchmark, both arms on the pre-`torch_grouped` expert path: **21.36 s/iter / 73.70 GB at offload 1.0 with 8 threads vs 22.79 / 76.78 at offload 0.5 single-threaded** — strictly dominates the previous champion, but the arms differ in offload fraction too, so the delta is not threading alone (§C1b; the clean offload-1.0 single-thread arm was never run). Exactly neutral with offload off |
| `OMP_WAIT_POLICY=PASSIVE` | set automatically whenever `OMP_NUM_THREADS` > 1 (override with `ISAMBARD_OMP_WAIT_POLICY`). Not decoration: GNU OpenMP idle threads spin-wait, and these workloads are host-launch-bound, so ACTIVE spin can cost more launch throughput than the threaded Adam saves |
| `NVTE_CPU_OFFLOAD_V1=1` | TE fine-grained CPU activation-offload path (TE ≥ 2.10) |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | reduces allocator fragmentation. Overridable via `ISAMBARD_CUDA_ALLOC_CONF`; a measured `False` arm (512-GPU Nano pretrain, 2026-08-14) showed no fast-regime difference and did not move the post-save collective-slowdown bug, so the default stands. The CXI `sysnc_memops returned -22` warnings under `FI_LOG_LEVEL=warn` appear in both modes — they are about NCCL's own cuMem buffers, not this allocator |
| `TORCH_CUDA_ARCH_LIST=9.0` | GH200; also guards `sm_90a` arch-string parsing in JIT builds |
| `CUDA_HOME=/usr/local/cuda` | the **image's** toolkit for JIT builds (Triton, TE, dataset helpers) — deliberately not the host HPC-SDK path the shim scrubs |

Caches: `HF_HOME=/projects/a5k/public/hf`, `NEMO_HOME`, `WANDB_DIR`, `TMPDIR` are shared as
before. `WANDB_CACHE_DIR` and `WANDB_CONFIG_DIR` are one folder each per account beside `WANDB_DIR`
(`/projects/a5k/public/logs/wandb_cache_$USER`, `wandb_config_$USER`): unset, W&B keeps both under
`$HOME`, whose quota is small. For the same reason `scripts/run_unit_tests.sh` sets `TRITON_CACHE_DIR`
and `TRITON_HOME` to `$CLUSTER_NODE_CACHE_ROOT/triton_cache_unit_tests_$USER` and `triton_home_unit_tests_$USER`
(node-local `/tmp` on Isambard), as the launcher does for a job. `HYBRID_EP_CACHE_DIR=$TMPDIR/hybrid_ep_jit` roots deep_ep's HybridEP JIT kernels
(`<dir>/.deepep/hybrid_ep/jit/proc-<pid>`, a new directory of under 1 MB per process that is never
reused); unset, `$HOME` takes its place, so they would accumulate in the bind-mounted host home. In
a training launch `TMPDIR` is job-scoped node-local `/tmp`, so they go with the allocation. **`HF_DATASETS_CACHE` is scoped to the container *and* to the account** —
`/projects/a5k/public/hf/datasets_container_$USER`, overridable with
`GEODESIC_HF_DATASETS_CACHE` (the per-user pattern `APPTAINER_CACHEDIR` already uses in
`pipeline_env_config.env`). Two independent reasons, and each fails deep inside a job rather
than at launch:

- **Version scoping.** A processed-dataset cache shared with a different major `datasets`
  version fails with `DatasetInfo.from_directory ... must be called with a dataclass`.
- **Ownership.** `datasets` creates its cache tree mode 0755, so a single directory shared
  between accounts is writable only by whoever populated it first; every other account then
  fails taking the dataset lock, part-way through a download that has already run.

`validate` scores the writability of whichever path is in force, so an override pointing at
a directory this account cannot write surfaces there instead of mid-job. A mistyped but
creatable path is not caught — the check creates it and passes. Hub downloads
(models/tokenizers under `HF_HOME`) stay shared, since those are version-neutral.

### Reproducibility / provenance

- Setup step 1 writes `${SIF}.source.txt` — image URI, digest labels, pull date, `apptainer
  inspect` output.
- Setup step 2 writes `<slingshot-dir>/provenance.txt` — component versions, SIF, builder,
  build host, and the host libfabric the stack was built against.
- Setup step 3 writes `<overlay>/provenance.txt` — package list and why.
- `pipeline_training_launch.sh` echoes the first two into **every job log**, followed by the
  host libfabric the run binds and loads (`host libfabric (bound at runtime)`, from
  `pipeline_env_config.env`). The two libfabric lines can differ: the stack built against 1.22.0
  runs on 2.3.1 through the unchanged `libfabric.so.1` soname. So any run's exact stack is
  recoverable from its output alone. Combined with the run identity below, that closes the loop
  from a W&B run to the container it ran in.

## Image qualification

Policy: **prefer the newest stack that works.** Candidate tags are tried newest-first
(`GEODESIC_CONTAINER_IMAGE_TAG=<tag>` plus `GEODESIC_CONTAINER_SIF=<path>` keeps candidates
side by side), and the newest tag that clears all four gates becomes the one-line committed
default in `pipeline_env_config.env`. The original INFR-68 ladder
(`26.06 → 26.02.nemotron_3_super → 25.11 → 25.09`) stopped at `26.02.nemotron_3_super`
because `26.06` ships CUDA 13.2 (nvvm 13.2.78), which the compat table in D6b rules out on
the R565 driver. **2026-07-29 re-qualification: `26.04` (CUDA 13.1, compat 590.48.01) does run
on the R565 driver and is now the default** — validator 18/18, FT smoke, and a 48-iter ladder
on an identical nodelist (evidence:
`docs/investigations/120b-gbs64-host-overhead-investigation.md` §9.8; plain-config 26.04
regresses ~1–2 s via end-of-step skew, and the adopted `optimizer_offload_fraction: 0.5`
config wins outright at 25.66 vs 26.70). `26.06` was driver-blocked on R565 (its CUDA 13.2
compat rejects that driver) and starts on R580 (`validate` 20/21, job 7179097: only `grouped_gemm`
fails, absent from the 26.06 overlay); it has not been qualified by a training run. Per-image evidence
otherwise lives in the INFR-68 PR. The same newest-first policy applies to the Option-B
build pins.

A tag qualifies when:

1. **`validate` is all-green** — imports, GPU op, import-path resolution, CXI plugin `CDLL`,
   ft flags, dataset-helpers JIT, and `nvidia-smi` showing the image's CUDA (which is itself
   the proof that `--nv` + compat injection works on the host driver).
2. **2-node NCCL smoke** shows `Using network AWS Libfabric` and busbw ≥ 100 GB/s.
3. **The Nano quickstart trains multi-node** — loss decreasing, no NaN — both with FT and
   with `--disable-ft`.
4. **The Super-120B benchmark holds its iteration time.**
   `configs/quickstart/nemotron_super_quickstart_sft.yaml` (TP1 · CP4 · EP4 · PP8 · ETP1 ·
   DP2 → 64 GPUs = 16 nodes, seq 32K, GBS 128 since 2026-08-05), scored
   as the **mean of iterations 10–30**
   (past the JIT/comm-init-dominated first iters), must clear two bars: the **absolute gate
   of < 40 s/iter**, and **no regression against the previously qualified tag's recorded
   number** measured on the identical nodelist (same-nodes A/B — Dragonfly placement alone
   moves this workload by ~2.7 s/iter, so a cross-allocation comparison proves nothing).
   Record the new number in the qualification note so the next bump has a baseline.

Current numbers on that config (GBS 128): **31.562 s/iter** anchor =
**167.4 TFLOP/s/GPU** model-FLOPs, 0 NaN — `torch_grouped` experts with
optimizer CPU offload OFF. (At the old GBS-64 workload the same posture measured 17.099 =
154.5 TFLOP/s/GPU, held over a 100-iteration soak at the 128-GPU posture: no iter > 1.5×
median, −0.37% drift.) Placement is still worth ~2%: the previous champion measured 20.66/20.81/21.14 on
three different 16-node placements inside one allocation, so a quoted number without its
nodelist is soft at that level.
Superseded predecessors on this config, newest first: 20.66 (`cublas_grouped` per-expert
loop, same offload-off posture, 81.4 GB peak on the heavy MoE stage), 21.78 (offload 0.5,
26.02 image), 25.66 (26.04 qualification, TEGroupedMLP), ~27.6 (the July
fusion/manual-GC/telemetry ladder). The 40 s/iter gate is set to
discriminate health from degradation, not to be tight: TCP-fallback NCCL or a broken
toolchain shows up as 1.5–70×, far above the line. For history, the last same-nodes A/B
against the (now retired) bare-metal venv measured bare-metal **37.07 s/iter** vs container
**31.27 s/iter** at the then-current config — the container was **15.7% faster** at identical
loss.

## Profiling a training run

Profiling is env-var driven and works on any launch — there is no separate profiling config.
`scripts/profiling/profiler_callback.py` (a bridge `Callback`, default OFF) captures full
optimizer steps with `record_shapes=True` and, by default, `with_stack=True`. The
step-by-step walkthrough is [docs/profiling-quickstart.md](profiling-quickstart.md); for how
to read torch profiles in general, see Quentin Anthony's tutorial:
<https://github.com/Quentin-Anthony/torch-profiling-tutorial>.

The 25-iteration capture of the champion 120B workload, at iterations 10 and 20, on ranks 0
(pipeline stage 0) and 9 (an interior MoE-heavy stage):

```bash
ISAMBARD_TORCH_PROFILE=1 ISAMBARD_TORCH_PROFILE_ITERS=10,20 ISAMBARD_TORCH_PROFILE_RANKS=0,9 \
  isambard_sbatch --nodes=16 pipeline_training_submit.sbatch \
  configs/quickstart/nemotron_super_quickstart_sft.yaml super sft \
  train.train_iters=25 checkpoint.load=null checkpoint.save=null \
  logger.wandb_exp_name=nemotron_super_quickstart_sft_profile
```

`checkpoint.load=null` is already the default of the quickstart config. The command keeps it so
that it stays safe when pasted against a config whose `checkpoint.load` names a checkpoint
directory. A run that finds a finished checkpoint there resumes, runs zero iterations, leaves an
empty profile directory and reports no error.

`checkpoint.save=null` keeps a profiling run from writing a checkpoint of more than 200 GB.

Knobs: `ISAMBARD_TORCH_PROFILE=1` (or a path, to override the default output root
`/projects/a5k/public/profiles`), `ISAMBARD_TORCH_PROFILE_ITERS` (comma-separated, 1-based;
one trace file per rank per iteration), `ISAMBARD_TORCH_PROFILE_RANKS` (default `0`),
`ISAMBARD_TORCH_PROFILE_WAIT` (legacy single capture at iteration WAIT+2, used only when
`_ITERS` is unset), `ISAMBARD_TORCH_PROFILE_WITH_STACK` (`1`, the default, records Python
stacks for host attribution; `0` drops them for a timing breakdown, since stack walking
inflates CPU-side launch time and trace size; any other value raises at startup).

For memory questions rather than time questions, CUDA memory-history snapshots are driven
by config, not env vars: `profiling.record_memory_history=true`,
`profiling.profile_ranks=[...]`, `profiling.memory_snapshot_path=<path>`. Recording is
armed before model construction; snapshots are dumped per logging interval, after every
checkpoint save (`_post_save_iter<N>_rank-<R>` suffix), and on OOM. See
`docs/profiling-quickstart.md` "CUDA memory-history snapshots".

Artifacts land in `<root>/<wandb-exp-name>/<run-id>/`: the per-rank Chrome traces
(`rank<R>.iter<N>.chrome_trace.json.gz`, open in Perfetto or `chrome://tracing`),
`provenance.txt` (commit — resolved in a linked git worktree too, and read from a `REVISION`
file when the code is a `git archive` snapshot with no `.git` — run id, raw-log path, world
info, `with_stack`),
`config_snapshot.yaml` (the override YAML verbatim — for a `base_config:` overlay that is the
overlay alone, with its base named by a relative path), `resolved_config_snapshot.yaml` (the
FULL merged config including the composed base, recipe defaults and CLI overrides — **this** is
the authoritative reproduction source), and
`raw_log_snapshot.out`. Send the whole directory when sharing: traces are only interpretable
alongside the config and commit.

## Run identity

Every launch through `pipeline_training_launch.sh` mints `ISAMBARD_RUN_ID` =
`<launch-timestamp>-j<slurm-job-id>`, which joins the three places a run leaves artifacts:

- **Job log** — echoed in the launch banner; `/projects/a5k/public/logs/megatron_runs/by-run-id/<run-id>.out` symlinks to
  the raw `train-<jobid>.out`.
- **Profiles** — names the per-launch output subdirectory and is recorded in
  `provenance.txt`.
- **W&B** — `RunIdentityCallback` (`scripts/telemetry/run_identity.py`, registered on every
  training run) stamps `run/isambard_run_id`, `run/raw_log_path`, `run/slurm_job_id` into the
  run summary, plus `run/switch_count` and `run/switch_spread` — the run's Dragonfly placement,
  read from the launcher's `ISAMBARD_SWITCH_SPREAD`. The placement keys are absent on runs not
  started through `pipeline_training_launch.sh`, since `scontrol` is unavailable inside the
  container and only the launcher can derive them. For a config that pins its code (a `code_identity:` block), the
  same callback writes the launcher's code-identity record (`ISAMBARD_CODE_IDENTITY`: what the block states, what
  was measured, the differences) into the run's **config** under `code_identity`; the key is absent for a config
  that pins no code (`scripts/training/code_identity.py`).
## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `FATAL [env-config]: SIF not found` | Image not pulled here: `bash pipeline_env_setup.sh`. |
| `FATAL [env-config]: Slingshot NCCL stack not built` | `bash pipeline_env_setup.sh` on a GPU node (one-time per image tag, ~20 min). |
| `FATAL [env-config]: Slingshot build predates the hostlibs dir` | Pre-D5 build: `bash pipeline_env_setup.sh --force`. |
| NCCL log shows `NET/Socket`, or bandwidth ~2 GB/s | CXI plugin not loading — **never** "fix" this by loading `brics/apptainer-multi-node`/`adapt.sh` (D1). Run with `NCCL_DEBUG=INFO` and look for `AWS Libfabric`; `ctypes.CDLL(os.environ["NCCL_NET_PLUGIN"])` inside the container names the missing soname (usually a missing `/host/usr/lib64` bind, a missing `hostlibs` symlink, or a plugin built against the wrong libfabric). |
| `megatron.bridge` imports from the image, not the repo | The image ships a regular `megatron` package — D3 contingency (derived SIF with the megatron packages uninstalled). `validate` catches this. |
| Recipe load fails `peft>=0.17.0 is required ... found peft==0.13.2` | Overlay not populated: `bash pipeline_env_setup.sh --only overlay` (D3b). |
| `WARNING [env-activate]: CONTAINER_PYTHON_OVERLAY ... configured but does not exist` | Same fix; the warning exists so this never degrades silently. |
| `torch.compile`/inductor or JIT-fuser warmup dies with `ld: cannot find /lib64/libc.so.6` (or `/usr/lib64/libc_nonshared.a`) | The raw host `/host/usr/lib64` reached `LD_LIBRARY_PATH` and inductor turned it into a `-L` dir (D5). Check nothing re-added it; only `<slingshot-dir>/hostlibs` belongs there. Warm inductor caches can hide this, so reproduce with a cold cache. |
| `ft_launcher` rejects `--ft-rank-*` flags | Image NVRX too old: `--disable-ft`, or qualify a newer image (D6). |
| `RuntimeError: ...gradient_accumulation_fusion...` | Should not happen — the image ships APEX. It means the payload is not running in this container (e.g. a hand-rolled `python` outside the shim). |
| CUDA "driver too old" / `Error 803` at startup | Compat-lib handling (D6b). `803` means the image's CUDA is too new for the driver — that image cannot be qualified; drop a rung on the ladder. |
| `DatasetInfo.from_directory ... must be called with a dataclass` | A processed-dataset cache written by a different `datasets` major version — keep `HF_DATASETS_CACHE` scoped (D7). |
| `PermissionError` / `Permission denied` on a lock file under `HF_DATASETS_CACHE`, part-way through a dataset download | That cache tree belongs to another account (`datasets` creates it mode 0755). The default is per-user; if the path was overridden to a shared one, point `GEODESIC_HF_DATASETS_CACHE` at a path this account owns (D7). `validate` scores this, so run it after any override. |
| Apptainer fills `$HOME` | Never point `APPTAINER_CACHEDIR`/`APPTAINER_TMPDIR` at `$HOME`; the config refuses to run if you do. |
| Host libfabric path missing after a cluster upgrade | Override `GEODESIC_CONTAINER_HOST_LIBFABRIC` (`ls -d /opt/cray/libfabric/*`) and rebuild the Slingshot stack. |

## History

The bare-metal venv environment (a 435-line installer plus 12 order-dependent ARM
workarounds) was retired in the PR that introduced this document; its pinned versions and
every workaround are preserved in the "Retired from geodesic-megatron" Slack canvas in
`#megatron`, not in this repo. (The `.venv` that remains is dev tooling only — ruff,
pre-commit, the Claude Code hooks — and carries no torch.)
