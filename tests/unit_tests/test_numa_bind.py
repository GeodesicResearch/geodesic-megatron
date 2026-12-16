# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The ``numa_bind:`` launch block (``scripts/training/numa_bind.py``): the block, the launcher's plan and the bind it
starts each node's rank launcher under, and each rank's check of its own policy.

The policy checks run real ``numactl`` processes on node 0, which every host has. The launcher's test runs the real
``pipeline_training_launch.sh`` under PipelineShell, whose ``numactl`` stub records the bind and runs the command it
wraps, so the test does not depend on the host's NUMA layout.
"""

import subprocess
import sys

import pytest
import yaml
from scripts.training import numa_bind
from scripts.training.numa_bind import (
    MemoryPolicy,
    NumaBind,
    NumaBindError,
    launch_words,
    parse_numa_bind,
    parse_policy,
    require_bound,
)

from tests.unit_tests.child_process import REPO_ROOT
from tests.unit_tests.launcher_harness import RANK_LAUNCHERS, Launcher
from tests.unit_tests.stubbed_shell import PipelineShell


BLOCK = {"memory_nodes": "0-3", "check_seconds": 60, "alert_gb": 1.0, "report_seconds": 3600}
BIND = NumaBind(memory_nodes="0-3", check_seconds=60, alert_gb=1.0, report_seconds=3600)

# numactl --show under `numactl --membind=0-3`, and under the default policy, on a GH200 node.
SHOWN_BOUND = """policy: bind
preferred node: 0
physcpubind: 0 1 2 3
cpubind: 0 1 2 3
nodebind: 0 1 2 3
membind: 0 1 2 3
preferred: 0 1 2 3
"""
SHOWN_DEFAULT = """policy: default
preferred node: current
physcpubind: 0 1 2 3
cpubind: 0 1 2 3
nodebind: 0 1 2 3
membind: 0 1 2 3 4 12 20 28
"""


def _config(tmp_path, block, name="config.yaml"):
    path = tmp_path / name
    document = {"train": {}} if block is None else {"train": {}, "numa_bind": block}
    path.write_text(yaml.safe_dump(document))
    return path


class TestTheBlock:
    def test_a_block_reads_as_its_bind(self):
        assert parse_numa_bind(BLOCK, "c.yaml: numa_bind") == BIND
        assert BIND.nodes == (0, 1, 2, 3)

    def test_a_single_node_may_be_a_yaml_integer(self):
        assert parse_numa_bind({**BLOCK, "memory_nodes": 0}, "c.yaml: numa_bind").memory_nodes == "0"

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"memory_nodes": "0-"}, "memory_nodes"),
            ({"memory_nodes": "3-0"}, "descends"),
            ({"memory_nodes": "0-3; rm -rf /"}, "memory_nodes"),
            ({"memory_nodes": True}, "memory_nodes"),
            ({"memory_nodes": -1}, "memory_nodes"),
            ({"memory_nodes": [0, 1]}, "memory_nodes"),
            ({"check_seconds": 0}, "check_seconds"),
            ({"check_seconds": True}, "check_seconds"),
            ({"report_seconds": 1.5}, "report_seconds"),
            ({"alert_gb": 0}, "alert_gb"),
            ({"alert_gb": float("nan")}, "alert_gb"),
            ({"alert_gb": "1"}, "alert_gb"),
        ],
    )
    def test_a_bad_value_is_refused_naming_its_key(self, change, message):
        with pytest.raises(NumaBindError, match=message):
            parse_numa_bind({**BLOCK, **change}, "c.yaml: numa_bind")

    def test_an_unknown_or_missing_key_is_refused(self):
        with pytest.raises(NumaBindError, match="unknown keys \\['cpu_nodes'\\]"):
            parse_numa_bind({**BLOCK, "cpu_nodes": "0-3"}, "c.yaml: numa_bind")
        with pytest.raises(NumaBindError, match="missing keys \\['alert_gb'\\]"):
            parse_numa_bind({key: value for key, value in BLOCK.items() if key != "alert_gb"}, "c.yaml: numa_bind")

    def test_the_launch_words_bind_the_blocks_nodes(self):
        assert launch_words(BIND) == ["numactl", "--membind=0-3"]


class TestThePlan:
    def test_a_config_with_a_block_prints_the_launch_words(self, tmp_path, capsys):
        assert numa_bind.main(["plan", "--config", str(_config(tmp_path, BLOCK))]) == 0
        assert capsys.readouterr().out == "numactl --membind=0-3\n"

    def test_a_config_without_a_block_prints_nothing(self, tmp_path, capsys):
        assert numa_bind.main(["plan", "--config", str(_config(tmp_path, None))]) == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "carries no numa_bind: block" in captured.err

    def test_a_bad_block_exits_1_naming_it(self, tmp_path, capsys):
        assert numa_bind.main(["plan", "--config", str(_config(tmp_path, {**BLOCK, "alert_gb": 0}))]) == 1
        assert "FATAL [numa-bind]" in capsys.readouterr().err


class TestThePolicy:
    def test_numactls_bound_policy_reads_as_bind_on_its_nodes(self):
        assert parse_policy(SHOWN_BOUND) == MemoryPolicy(policy="bind", membind=(0, 1, 2, 3))

    def test_output_without_a_policy_or_membind_line_is_refused(self):
        with pytest.raises(NumaBindError, match="no policy or no membind line"):
            parse_policy("physcpubind: 0 1\n")

    def test_a_rank_bound_to_the_blocks_nodes_passes(self):
        require_bound(BIND, parse_policy(SHOWN_BOUND), "c.yaml: numa_bind")

    @pytest.mark.parametrize(
        "policy",
        [parse_policy(SHOWN_DEFAULT), MemoryPolicy("bind", (0, 1)), MemoryPolicy("preferred", (0, 1, 2, 3))],
    )
    def test_a_rank_under_any_other_policy_is_refused(self, policy):
        with pytest.raises(NumaBindError, match="launch it through pipeline_training_launch.sh"):
            require_bound(BIND, policy, "c.yaml: numa_bind")

    def test_a_process_started_under_numactl_reads_its_bind_back(self):
        code = (
            "import subprocess; from scripts.training.numa_bind import read_policy; "
            "policy = read_policy(subprocess.run); print(policy.policy, policy.membind)"
        )
        bound = subprocess.run(
            ["numactl", "--membind=0", sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT
        )
        assert bound.returncode == 0, bound.stderr
        assert bound.stdout == "bind (0,)\n"

    def test_the_ranks_check_passes_under_the_bind_and_refuses_without_it(self):
        """``checked_numa_bind`` as each rank calls it, in a process started under the bind and in one started under
        another policy (local allocation), which a process started without numactl would also fail."""
        code = (
            "from pipeline.training.launch_checks import checked_numa_bind\n"
            "block = {'memory_nodes': '0', 'check_seconds': 60, 'alert_gb': 1.0, 'report_seconds': 3600}\n"
            "bind, policy = checked_numa_bind({'numa_bind': block}, 'c.yaml')\n"
            "print(bind.memory_nodes, policy.policy, policy.membind)\n"
        )
        bound = subprocess.run(
            ["numactl", "--membind=0", sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT
        )
        assert bound.returncode == 0, bound.stderr
        assert bound.stdout.splitlines()[-1] == "0 bind (0,)"
        unbound = subprocess.run(
            ["numactl", "--localalloc", sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT
        )
        assert unbound.returncode != 0
        assert "NumaBindError" in unbound.stderr and "policy local" in unbound.stderr


@pytest.fixture
def shell(tmp_path):
    shell = PipelineShell(tmp_path, record=("srun", "apptainer", "numactl", *RANK_LAUNCHERS))
    yield shell
    shell.remove_job_tmp_dirs()


class TestTheLauncher:
    """The real launcher, on a config with a block and on one without."""

    @pytest.mark.parametrize(("flags", "launcher"), [((), "ft_launcher"), (("--disable-ft",), "python")])
    def test_each_nodes_rank_launcher_starts_under_the_bind(self, tmp_path, shell, flags, launcher):
        config = _config(tmp_path, {**BLOCK, "memory_nodes": "0"}, "bound.yaml")
        launch = Launcher(tmp_path, shell)(None, *flags, config=config)
        assert launch.result.returncode == 0, launch.result.stderr
        assert "[numa-bind] each node's rank launcher starts under: numactl --membind=0" in launch.result.stdout
        (bind,) = [call["argv"] for call in launch.record["calls"] if call["cmd"] == "numactl"]
        assert bind[0] == "--membind=0" and bind[1] == launcher
        assert bind[2:] == launch.rank_argv

    def test_a_config_without_a_block_starts_its_rank_launcher_without_numactl(self, tmp_path, shell):
        launch = Launcher(tmp_path, shell)(None, "--disable-ft")
        assert launch.result.returncode == 0, launch.result.stderr
        assert launch.rank_argv[:2] == ["-m", "torch.distributed.run"]
        assert not [call for call in launch.record["calls"] if call["cmd"] == "numactl"]
        assert "[numa-bind]" not in launch.result.stdout

    def test_a_bad_block_stops_the_launch_before_srun(self, tmp_path, shell):
        config = _config(tmp_path, {**BLOCK, "memory_nodes": "0-"}, "bad.yaml")
        launch = Launcher(tmp_path, shell)(None, config=config)
        assert launch.result.returncode == 1
        assert "FATAL [numa-bind]" in launch.result.stderr
        assert not launch.srun_called
