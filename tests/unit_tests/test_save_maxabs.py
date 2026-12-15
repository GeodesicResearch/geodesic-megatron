# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for scripts/checkpoint/save_maxabs.py (a save's largest absolute values against an earlier save's).

The saves are real PyTorch DCP folders written by ``torch.distributed.checkpoint.save`` in one process, with model
tensors, optimizer state and a bytes entry, as a Megatron torch_dist save holds them.
"""

import io
import json
import math
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
import yaml
from scripts.checkpoint import save_maxabs as sm
from scripts.telemetry import gate_outcome
from scripts.training import save_check


PREFIXES = ("decoder.", "embedding.", "output_layer.")
SPEC = {"factor": 100.0, "floor": 1e-4, "tensor_prefixes": list(PREFIXES)}


def write_save(root: Path, iteration: int, scale: dict[str, float] | None = None) -> Path:
    """A DCP save at ``root/iter_<iteration>`` whose tensors are fixed values, each multiplied by ``scale[key]``."""
    tensors = {
        "decoder.layers.0.mlp.linear_fc1.weight": torch.tensor([[0.5, -2.0], [1.0, 0.25]], dtype=torch.bfloat16),
        "decoder.layers.0.mlp.router.expert_bias": torch.zeros(4, dtype=torch.float32),
        "embedding.word_embeddings.weight": torch.tensor([[-3.0, 0.5], [0.125, 1.5]], dtype=torch.bfloat16),
        "output_layer.weight": torch.tensor([[0.75, -0.5]], dtype=torch.bfloat16),
        "chained_0.optimizer.state.exp_avg": torch.full((2,), 1e6),
    }
    state = {key: value * (scale or {}).get(key, 1.0) for key, value in tensors.items()}
    state["decoder.layers.0.mlp.linear_fc1._extra_state"] = io.BytesIO(b"te metadata")
    save = root / f"iter_{iteration:07d}"
    dcp.save(state, checkpoint_id=str(save))
    return save


def write_spec(tmp_path: Path, **changes) -> Path:
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({**SPEC, **changes}))
    return path


def test_the_table_holds_each_model_tensors_largest_absolute_value(tmp_path):
    largest = sm.tensor_maxabs(write_save(tmp_path, 10), PREFIXES)
    assert largest == {
        "decoder.layers.0.mlp.linear_fc1.weight": 2.0,
        "decoder.layers.0.mlp.router.expert_bias": 0.0,
        "embedding.word_embeddings.weight": 3.0,
        "output_layer.weight": 0.75,
    }


def test_a_save_with_no_tensor_under_the_prefixes_is_refused(tmp_path):
    with pytest.raises(ValueError, match="holds no tensor whose key starts with"):
        sm.tensor_maxabs(write_save(tmp_path, 10), ("mtp.",))


def test_a_tensor_holding_a_nan_tables_as_nan(tmp_path):
    save = write_save(tmp_path, 10, scale={"output_layer.weight": math.nan})
    assert math.isnan(sm.tensor_maxabs(save, PREFIXES)["output_layer.weight"])


@pytest.mark.parametrize(
    "value, reference, over",
    [
        (199.0, 2.0, False),  # within 100 times
        (201.0, 2.0, True),  # over 100 times
        (0.009, 0.0, False),  # a zero reference counts as the floor: 100 x 1e-4 = 0.01
        (0.011, 0.0, True),
        (math.nan, 2.0, True),  # a value that is not a number fails
        (math.inf, 2.0, True),
    ],
)
def test_a_tensor_fails_over_the_factor_times_its_floored_reference(value, reference, over):
    missing, too_big = sm.judge({"w": value}, {"w": reference}, 100.0, 1e-4)
    assert missing == [] and too_big == (["w"] if over else [])


def test_a_tensor_the_reference_lacks_is_named():
    missing, too_big = sm.judge({"w": 1.0, "new": 1.0}, {"w": 1.0}, 100.0, 1e-4)
    assert missing == ["new"] and too_big == []


def run_main(tmp_path: Path, save: Path, reference: str, name: str) -> tuple[int, str, dict]:
    table, verdict = tmp_path / f"{name}.json", tmp_path / f"{name}.verdict"
    status = sm.main(
        ["--spec", str(write_spec(tmp_path)), "--save", str(save), "--reference", reference,
         "--table", str(table), "--verdict", str(verdict)]
    )  # fmt: skip
    return status, verdict.read_text(), json.loads(table.read_text())


def test_the_first_save_is_tabled_against_no_reference(tmp_path):
    status, verdict, table = run_main(tmp_path, write_save(tmp_path / "run", 10), "none", "first")
    assert status == 0
    assert verdict == "PASS iteration 10 against no reference: 4 tensors tabled\n"
    assert not (tmp_path / "first.verdict.partial").exists()
    assert table["iteration"] == 10 and table["tensors"]["embedding.word_embeddings.weight"] == 3.0
    assert table["spec"] == {**SPEC, "tensor_prefixes": list(PREFIXES)}


def test_a_save_within_the_factor_of_the_save_before_passes(tmp_path):
    _, _, _ = run_main(tmp_path, write_save(tmp_path / "run", 10), "none", "first")
    later = write_save(tmp_path / "run", 20, scale={"output_layer.weight": 50.0})
    status, verdict, _ = run_main(tmp_path, later, str(tmp_path / "first.json"), "second")
    assert status == 0
    assert verdict.startswith("PASS iteration 20 against the save of iteration 10 (")
    assert verdict.endswith("4 tensors within 100 times; the largest ratio is 50 (output_layer.weight)\n")


def test_a_tensor_blown_past_the_factor_fails_the_save(tmp_path):
    run_main(tmp_path, write_save(tmp_path / "run", 10), "none", "first")
    # A power of two keeps the bf16 values exact: 3 x 1024 = 3072.
    blown = write_save(tmp_path / "run", 20, scale={"embedding.word_embeddings.weight": 1024.0})
    status, verdict, table = run_main(tmp_path, blown, str(tmp_path / "first.json"), "second")
    assert status == 1
    assert verdict.startswith("FAIL iteration 20 against the save of iteration 10 (")
    assert (
        "1 of 4 tensors over 100 times the reference (floor 0.0001): embedding.word_embeddings.weight 3072 vs 3;"
        in (verdict)
    )
    assert verdict.endswith("0 not in the reference: none\n")
    assert table["tensors"]["embedding.word_embeddings.weight"] == 3072.0


def test_a_tensor_missing_from_the_reference_fails_the_save(tmp_path):
    run_main(tmp_path, write_save(tmp_path / "run", 10), "none", "first")
    table = json.loads((tmp_path / "first.json").read_text())
    del table["tensors"]["output_layer.weight"]
    (tmp_path / "first.json").write_text(json.dumps(table))
    status, verdict, _ = run_main(tmp_path, write_save(tmp_path / "run", 20), str(tmp_path / "first.json"), "second")
    assert status == 1 and verdict.endswith("1 not in the reference: output_layer.weight\n")


@pytest.mark.parametrize(
    "changes",
    [{"factor": 1.0}, {"factor": float("nan")}, {"factor": float("inf")}, {"factor": True}, {"floor": 0.0},
     {"floor": float("nan")}, {"tensor_prefixes": []}, {"tensor_prefixes": ["decoder.", ""]},
     {"tensor_prefixes": "decoder."}, {"extra": 1}],
)  # fmt: skip
def test_the_spec_refuses_a_bad_setting(tmp_path, changes):
    """A NaN factor would compare false against every tensor's value, so every tensor would fail and stop the
    stage."""
    with pytest.raises(ValueError):
        sm.load_spec(write_spec(tmp_path, **changes))


def test_the_spec_refuses_a_missing_setting(tmp_path):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({"factor": 100.0, "floor": 1e-4}))
    with pytest.raises(ValueError, match=r"missing keys \['tensor_prefixes'\]"):
        sm.load_spec(path)


def test_the_guard_passes_the_tools_own_no_reference_and_reads_its_own_outcomes():
    """scripts/training/save_check.py runs under Python 3.6 and cannot import this tool or gate_outcome.py, so it
    holds copies of the two values they share."""
    assert save_check.NO_REFERENCE == sm.NO_REFERENCE
    assert save_check.VERDICT_OUTCOMES == gate_outcome.OUTCOMES


@pytest.mark.parametrize("folder", ["iter_0000010", "latest"])
def test_a_save_that_cannot_be_read_is_not_evaluated_and_writes_no_table(tmp_path, folder):
    """A missing save and a folder that is not an iteration's save are no verdict on the weights, so neither is a
    FAIL."""
    (tmp_path / "latest").mkdir()
    table, verdict = tmp_path / "t.json", tmp_path / "t.verdict"
    status = sm.main(
        ["--spec", str(write_spec(tmp_path)), "--save", str(tmp_path / folder), "--reference", "none",
         "--table", str(table), "--verdict", str(verdict)]
    )  # fmt: skip
    assert status == 2 and not table.exists()
    assert verdict.read_text().startswith(f"NOT EVALUATED {tmp_path / folder} against none: ")


def test_a_reference_that_cannot_be_read_is_not_evaluated(tmp_path):
    save = write_save(tmp_path / "run", 20)
    status, verdict, _ = run_main(tmp_path, save, str(tmp_path / "absent.json"), "second")
    assert status == 2 and verdict.startswith(f"NOT EVALUATED {save} against {tmp_path / 'absent.json'}: ")


def test_a_spec_that_cannot_be_used_ends_not_evaluated_and_writes_no_verdict(tmp_path):
    verdict = tmp_path / "t.verdict"
    status = sm.main(
        ["--spec", str(write_spec(tmp_path, factor=1.0)), "--save", str(write_save(tmp_path / "run", 10)),
         "--reference", "none", "--table", str(tmp_path / "t.json"), "--verdict", str(verdict)]
    )  # fmt: skip
    assert status == 2 and not verdict.exists()


def test_the_120b_spec_reads_the_model_tensors_at_the_science_checks_factor_and_floor():
    spec = sm.load_spec(
        Path(__file__).resolve().parents[2] / "configs/control_pretraining/120b_baseline/checks/save_maxabs.yaml"
    )
    assert spec == {"factor": 100.0, "floor": 1e-4, "tensor_prefixes": PREFIXES}
