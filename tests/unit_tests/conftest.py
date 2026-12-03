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
import logging
import os
import subprocess
import sys
from collections.abc import MutableMapping
from pathlib import Path
from shutil import rmtree
from unittest.mock import patch

import pytest

from tests.unit_tests.repo_scripts import load_script
from tests.unit_tests.stubbed_shell import ALL_RECORDED, PIPELINE_RECORD_ENV, PipelineShell
from tests.unit_tests.worker_gpus import pinned_worker_gpu, xdist_worker_index


def drop_inherited_git_repository_variables(environ: MutableMapping[str, str]) -> None:
    """Remove from ``environ`` the variables git exports to hooks to select a repository (GIT_DIR, GIT_INDEX_FILE,
    GIT_WORK_TREE and their kind, as ``git rev-parse --local-env-vars`` lists them).

    The suite runs inside git's pre-commit hook. With them inherited, a test that runs git on a throwaway repository
    acts on the repository being committed instead: ``git init <path>`` re-initialises $GIT_DIR rather than creating
    ``<path>``.
    """
    names = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True, check=True
    ).stdout.split()
    for name in names:
        environ.pop(name, None)


drop_inherited_git_repository_variables(os.environ)

# The suite's cluster is Isambard on every host. The goldens and the literal paths the tests expect are Isambard's,
# and code that reads the cluster profile (pipeline.cluster.cluster_profile) answers for the cluster named here,
# whatever host the suite runs on. A test of another cluster names it.
os.environ["GEODESIC_CLUSTER"] = "isambard"


# Under pytest-xdist (scripts/run_unit_tests.sh runs `--dist loadfile`), tests that
# initialize torch.distributed in different files run concurrently and collide on
# the default MASTER_PORT (29500, EADDRINUSE). Assign each worker its own port at
# conftest-import time — before any test's os.environ.setdefault can pin the
# default — and re-pin it before every test, because several distributed-test
# teardowns pop MASTER_PORT from the environment (fine serially, but on a worker
# it would drop the next file back onto the shared default). Test files must use
# os.environ.setdefault for MASTER_PORT so the worker port stays authoritative.
# Serial runs (no PYTEST_XDIST_WORKER) are untouched.
#
# The base must carry per-SESSION entropy, not only per-worker: two suites running
# concurrently on one node (separate worktrees, or a gate retry racing an orphan of
# its own previous attempt) otherwise compute an identical port for the same worker
# index and the second to bind loses. That failure surfaces far from its cause —
# either DistNetworkError in whichever file happened to initialize torch.distributed,
# or a silent wedge where one worker stalls for minutes while the rest sit idle.
# The base is published into the environment by whichever process imports this file
# first (the xdist controller, before it spawns workers), so every worker of a run
# inherits one base while separate runs get different ones.
MASTER_PORT_BASE_ENV = "MEGATRON_TEST_MASTER_PORT_BASE"
_WORKER_PORT_STRIDE = 41
_MAX_WORKERS = 64
# Every port stays below Linux's default ephemeral range (ip_local_port_range starts at 32768), which the
# kernel hands to outgoing connections at any moment: a port picked in advance up there can be taken
# before the test binds it.
_BASE_PORT_MIN = 10000
_BASE_PORT_MAX = 32768
# A slot holds every worker port of one session whatever its offset within the stride.
_PORT_SLOT_WIDTH = _WORKER_PORT_STRIDE * (_MAX_WORKERS + 1)
_PORT_SLOTS = (_BASE_PORT_MAX - _BASE_PORT_MIN) // _PORT_SLOT_WIDTH


def resolve_master_port_base(env, pid):
    """Base port for this pytest session, in ``[_BASE_PORT_MIN, _BASE_PORT_MAX)``.

    An existing ``MASTER_PORT_BASE_ENV`` value wins, which is both how workers
    inherit the controller's choice and how a caller pins the base explicitly.
    Otherwise it is derived from ``pid`` so that two sessions whose pids differ by
    less than ``_WORKER_PORT_STRIDE * _PORT_SLOTS`` (328) never share a port, which
    covers suites launched together: their controllers get nearby pids, often
    consecutive ones. Every worker port of a session is congruent to its base modulo
    the stride, and the base's offset within the stride is the pid's, so pids that
    differ modulo the stride give disjoint ports outright; pids that agree modulo the
    stride take different slots, each wide enough for every worker.

    Pinning it is a per-invocation tool, not something to export from a shell
    profile: two sessions that inherit the same exported base recreate exactly
    the collision this function exists to prevent, and they do so silently,
    because an explicit base is honoured rather than second-guessed.
    """
    override = env.get(MASTER_PORT_BASE_ENV)
    if override:
        return int(override)
    offset = pid % _WORKER_PORT_STRIDE
    slot = (pid // _WORKER_PORT_STRIDE) % _PORT_SLOTS
    return _BASE_PORT_MIN + slot * _PORT_SLOT_WIDTH + offset


def resolve_worker_master_port(worker, base):
    """Port for one xdist worker (``gwN``), or None for a serial run."""
    index = xdist_worker_index(worker)
    if index is None:
        return None
    return str(base + _WORKER_PORT_STRIDE * (index + 1))


_MASTER_PORT_BASE = resolve_master_port_base(os.environ, os.getpid())
os.environ[MASTER_PORT_BASE_ENV] = str(_MASTER_PORT_BASE)
_xdist_worker = os.environ.get("PYTEST_XDIST_WORKER", "")
_XDIST_MASTER_PORT = resolve_worker_master_port(_xdist_worker, _MASTER_PORT_BASE)
if _XDIST_MASTER_PORT is not None:
    os.environ["MASTER_PORT"] = _XDIST_MASTER_PORT


# In Exclusive_Process compute mode scripts/run_unit_tests.sh asks for each xdist worker to be pinned to one
# GPU; tests/unit_tests/worker_gpus.py says why and how. The device is set here, at conftest import, before
# torch creates a context.
_XDIST_GPU = pinned_worker_gpu(os.environ, _xdist_worker, "/dev")
if _XDIST_GPU is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _XDIST_GPU

# Unit tests must not inherit the *submitting allocation's* size: on a SLURM
# compute node get_world_size_safe() falls back to SLURM_NTASKS, so a suite run
# inside an N-node tunnel silently sees world_size=N and world-size-dependent
# assertions (e.g. per-device throughput) fail. Tests that exercise the SLURM
# fallback deliberately build their env with patch.dict(clear=True), so
# scrubbing here does not affect them.
os.environ.pop("SLURM_NTASKS", None)


def pytest_runtest_setup(item):
    """Re-pin the per-xdist-worker MASTER_PORT and re-scrub SLURM_NTASKS.

    Both are import-time guarantees that individual tests can undo (teardown
    pops of MASTER_PORT; patch.dict tests that set SLURM_NTASKS), so they are
    re-established before every test.
    """
    if _XDIST_MASTER_PORT is not None:
        os.environ["MASTER_PORT"] = _XDIST_MASTER_PORT
    os.environ.pop("SLURM_NTASKS", None)


@pytest.fixture(autouse=True)
def config_world_size_function_is_restored():
    """Fail a test that leaves megatron.bridge.training.config.get_world_size_safe patched, and put the real one back.

    training/test_config.py's create_test_config_container patches it and its callers restore it by hand. A stub left
    in place would set the world size of every later test in the same pytest worker.
    """
    yield
    config_module = sys.modules.get("megatron.bridge.training.config")
    if config_module is None:
        return
    from megatron.bridge.utils.common_utils import get_world_size_safe

    leaked = config_module.get_world_size_safe is not get_world_size_safe
    config_module.get_world_size_safe = get_world_size_safe
    assert not leaked, "the test left megatron.bridge.training.config.get_world_size_safe patched"


def pytest_runtest_teardown(item, nextitem):
    """Enforce the setdefault convention loudly, at the offending test.

    A test that hard-assigns MASTER_PORT (instead of os.environ.setdefault)
    collides with concurrently-running workers; without this check the symptom
    is a nondeterministic EADDRINUSE in some OTHER test. This hook runs before
    fixture finalizers restore the environment, so the overwrite is still
    visible and attributed to the test that made it.
    """
    if _XDIST_MASTER_PORT is not None:
        current = os.environ.get("MASTER_PORT")
        assert current == _XDIST_MASTER_PORT, (
            f"{item.nodeid} overwrote MASTER_PORT to {current!r} (worker port is "
            f"{_XDIST_MASTER_PORT}); use os.environ.setdefault so the per-xdist-worker "
            "port stays authoritative."
        )


# The CPU tier runs the files that use the `cpu` marker on a host without torch and megatron.core.
# scripts/run_cpu_tests.sh starts that run and sets UNIT_TESTS_CPU_TIER=1. With the variable set, this file skips both
# imports, and each fixture below that needs them returns early. Inside the container the variable is unset.
CPU_TIER_ENV = "UNIT_TESTS_CPU_TIER"
CPU_TIER = os.environ.get(CPU_TIER_ENV) == "1"

if not CPU_TIER:
    import torch
    from megatron.core.msc_utils import MultiStorageClientFeature


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def pytest_configure(config):
    """Register custom markers for unit tests."""
    config.addinivalue_line(
        "markers",
        "pleasefixme: marks test as needing fixes (will be skipped in CI)",
    )
    config.addinivalue_line(
        "markers",
        "run_only_on: marks test to run only on specific hardware (CPU/GPU)",
    )
    config.addinivalue_line(
        "markers",
        "serial_gpu: test needs GPUs no xdist worker holds (it uses more than one GPU, or starts child "
        "processes with their own CUDA contexts); scripts/run_unit_tests.sh runs these serially when it pins "
        "workers to GPUs",
    )


@pytest.fixture(autouse=True)
def cleanup_local_folder():
    """Cleanup local experiments folder"""
    # Asserts in fixture are not recommended, but I'd rather stop users from deleting expensive training runs
    assert not Path("./NeMo_experiments").exists()
    assert not Path("./nemo_experiments").exists()

    yield

    if Path("./NeMo_experiments").exists():
        rmtree("./NeMo_experiments", ignore_errors=True)
    if Path("./nemo_experiments").exists():
        rmtree("./nemo_experiments", ignore_errors=True)


@pytest.fixture(scope="function", autouse=True)
def disable_msc():
    """Disable MSC for the tests."""
    if CPU_TIER:
        return  # MSC belongs to megatron.core, which the CPU tier does not install
    MultiStorageClientFeature.disable()


@pytest.fixture(autouse=True)
def reset_env_vars():
    """Reset environment variables"""
    # Store the original environment variables before the test
    original_env = dict(os.environ)

    # Run the test
    yield

    # After the test, restore the original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(autouse=True)
def check_gpu_requirements(request):
    """Fixture to skip tests that require GPU when CUDA is not available"""
    marker = request.node.get_closest_marker("run_only_on")
    if marker and "gpu" in [arg.lower() for arg in marker.args]:
        if CPU_TIER or not torch.cuda.is_available():
            pytest.skip("Test requires GPU but CUDA is not available")


@pytest.fixture(autouse=True)
def clear_lru_cache():
    """Clear LRU cache before each test to ensure test isolation."""
    if CPU_TIER:
        yield  # megatron.bridge needs torch to import, so these caches stay empty in the CPU tier
        return
    # Import the functions that use @lru_cache
    from megatron.bridge.training.utils.checkpoint_utils import read_run_config, read_train_state

    # Clear the cache before each test
    read_run_config.cache_clear()
    read_train_state.cache_clear()

    yield

    # Clear cache after each test as well
    read_run_config.cache_clear()
    read_train_state.cache_clear()


@pytest.fixture
def mock_distributed_environment():
    """Mock torch.distributed environment for testing."""
    with (
        patch("torch.distributed.is_initialized", return_value=False),
        patch("megatron.bridge.training.utils.checkpoint_utils.get_rank_safe", return_value=0),
        patch("megatron.bridge.training.utils.checkpoint_utils.get_world_size_safe", return_value=1),
    ):
        yield


@pytest.fixture
def sample_config_data():
    """Provide sample configuration data for testing."""
    return {
        "model": {"type": "gpt", "layers": 24, "hidden_size": 1024, "attention_heads": 16},
        "training": {"learning_rate": 1e-4, "batch_size": 32, "max_steps": 10000, "warmup_steps": 1000},
        "optimizer": {"type": "adam", "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
    }


@pytest.fixture
def sample_train_state_data():
    """Provide sample train state data for testing."""
    return {"iteration": 5000, "epoch": 10, "step": 50000, "learning_rate": 0.0001, "loss": 2.34}


@pytest.fixture
def pipeline_launch_shell(tmp_path):
    """A PipelineShell recording each launch (srun steps, rank launchers, script runs, sleeps, submissions, Hub calls)
    with PIPELINE_RECORD_ENV; apptainer is not recorded, since each launch's command records itself."""
    shell = PipelineShell(
        tmp_path, record=[name for name in ALL_RECORDED if name != "apptainer"], record_env=PIPELINE_RECORD_ENV
    )
    yield shell
    shell.remove_job_tmp_dirs()


@pytest.fixture(scope="module")
def run_module():
    """The repo-root pipeline_training_run.py (``repo_scripts.load_script``)."""
    return load_script("pipeline_training_run")


@pytest.fixture(scope="module")
def convert_module():
    """The repo-root pipeline_checkpoint_convert_hf.py (``repo_scripts.load_script``)."""
    return load_script("pipeline_checkpoint_convert_hf")


@pytest.fixture(scope="module")
def prepare_module():
    """The repo-root pipeline_data_prepare.py, loaded by path (repo_scripts.load_script)."""
    return load_script("pipeline_data_prepare")


def pytest_sessionfinish(session, exitstatus):
    # The CPU tier selects its tests by marker, so a run that collects no test stays a failure there.
    if exitstatus == 5 and not CPU_TIER:
        session.exitstatus = 0


@pytest.fixture(scope="module")
def gloo_group_of_one(tmp_path_factory):
    """A real single-process gloo process group, for code under test that runs collectives on CPU tensors.

    When no world is up it starts a one-process world through a file rendezvous (no port to collide on) and destroys
    it after the module; when another test file left a world up in this worker, possibly NCCL, it is a gloo group over
    that world.
    """
    created = not torch.distributed.is_initialized()
    if created:
        rendezvous = tmp_path_factory.mktemp("gloo_group_of_one") / "rendezvous"
        torch.distributed.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    assert torch.distributed.get_world_size() == 1
    yield torch.distributed.group.WORLD if created else torch.distributed.new_group(backend="gloo")
    if created:
        torch.distributed.destroy_process_group()


@pytest.fixture
def unpatched_grouped_extra_state(monkeypatch):
    """``TEGroupedLinear`` with its ``_split_extra_state`` unpatched, restored when the test ends.

    ``pipeline_training_run.main()`` installs ``pipeline.training.patches.grouped_extra_state`` for the whole process.
    A test that runs ``main()`` or installs the patch takes this fixture to start from the unpatched method.
    """
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    method = TEGroupedLinear._split_extra_state
    monkeypatch.setattr(TEGroupedLinear, "_split_extra_state", getattr(method, "__wrapped__", method))
    return TEGroupedLinear
