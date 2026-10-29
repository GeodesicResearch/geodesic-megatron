"""The whole-sample blend arithmetic of configs/control_pretraining/blend_samples.py, against Megatron's own sizing.

These tests moved here from test_control_pretraining_30b_trustedmonitor.py when the arithmetic left the chain
generator for its own module; the chain's own use of it (one pass per link) stays tested there.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from megatron.core.datasets.blended_megatron_dataset_builder import _get_size_per_split_per_dataset
from megatron.core.datasets.utils import get_blend_from_list, normalize

from tests.unit_tests.corpora_fixtures import importable


_CAMPAIGN_DIR = Path(__file__).resolve().parents[2] / "configs" / "control_pretraining"
importable(_CAMPAIGN_DIR)
import blend_samples  # noqa: E402


@pytest.mark.parametrize(
    "total,weights,parts",
    [
        (10, ["0.5", "0.25", "0.25"], [5, 3, 2]),  # quotas 5, 2.5, 2.5: the tie goes to the earlier weight
        (5, ["1", "1"], [3, 2]),
        # quotas 2.335893, 1.334802, 3.329305: the one remaining sample goes to the largest remainder
        (7, ["0.333699", "0.190686", "0.475615"], [3, 1, 3]),
    ],
)
def test_apportion_splits_exactly_by_largest_remainder(total, weights, parts):
    assert blend_samples.apportion(total, weights) == parts


def test_apportion_refuses_a_part_that_rounds_to_zero():
    with pytest.raises(ValueError, match="cannot give every one"):
        blend_samples.apportion(2, ["0.9", "0.05", "0.05"])


# A real link size of the trustedmonitor chain (174 iterations at a global batch of 256).
LINK_SIZE = 174 * 256


def _megatron_targets(counts: list[int]) -> list[int]:
    """Megatron's own per-corpus targets for a blend weighted in these whole samples."""
    (targets,) = zip(*_get_size_per_split_per_dataset(normalize([float(c) for c in counts]), [sum(counts)]))
    return list(targets)


# Counts at LINK_SIZE that Megatron rounds up (7 of them) and that it builds exactly (7 others).
OVERSHOOTING = [c for c in range(1, 2000) if blend_samples.megatron_target(c, LINK_SIZE) != c][:7]
EXACT = [c for c in range(1, 2000) if blend_samples.megatron_target(c, LINK_SIZE) == c][:7]


@pytest.mark.parametrize("count", OVERSHOOTING + EXACT)
def test_megatron_target_is_the_count_megatrons_own_sizing_builds(count):
    assert blend_samples.megatron_target(count, LINK_SIZE) == _megatron_targets([count, LINK_SIZE - count])[0]


def test_both_kinds_of_count_occur_at_a_real_link_size():
    assert len(OVERSHOOTING) == len(EXACT) == 7


def test_settling_makes_every_count_exact_and_moves_none_by_more_than_one():
    counts = OVERSHOOTING + EXACT
    counts.append(LINK_SIZE - sum(counts))
    settled = blend_samples.settle_on_megatron_targets(counts, LINK_SIZE)
    assert sum(settled) == LINK_SIZE
    assert _megatron_targets(settled) == settled
    assert all(abs(a - b) <= 1 for a, b in zip(settled, counts))


def test_a_count_with_no_partner_to_trade_with_is_refused():
    with pytest.raises(ValueError, match="no single-sample trade"):
        blend_samples.settle_on_megatron_targets([OVERSHOOTING[0]], LINK_SIZE)


def test_megatron_reads_a_settled_blend_as_exactly_its_sample_counts():
    """A blend whose weights are settled whole counts builds exactly those counts, read as Megatron reads them."""
    counts = blend_samples.settle_on_megatron_targets(
        OVERSHOOTING + EXACT + [LINK_SIZE - sum(OVERSHOOTING + EXACT)], LINK_SIZE
    )
    blend = [item for count in counts for item in (str(count), f"/p/corpus{count}")]
    prefixes, weights = get_blend_from_list(blend)
    assert prefixes == [f"/p/corpus{count}" for count in counts]
    assert _megatron_targets([int(w) for w in weights]) == counts
