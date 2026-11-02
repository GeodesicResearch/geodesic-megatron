"""The whole-sample blend arithmetic of configs/control_pretraining/blend_samples.py, against Megatron's own sizing."""

from __future__ import annotations

import pytest
from megatron.core.datasets.utils import get_blend_from_list

from tests.unit_tests.campaign_config import assert_iterations_are_the_minimal_cover, megatron_targets
from tests.unit_tests.corpora_fixtures import load_campaign_module


blend_samples = load_campaign_module("blend_samples")


@pytest.mark.parametrize("share", [0.5, 0.25])
@pytest.mark.parametrize("tokens", [3_000_000_001, 400_000_001, 32_769, 12_345_678_901])
def test_a_pass_is_the_minimal_cover_of_the_corpus_at_its_share_of_each_batch(tokens, share):
    """The pass is the fewest iterations whose corpus shares hold the corpus once."""
    lengths = blend_samples.pass_lengths(tokens, 32768, 256, share)
    assert lengths.samples_per_pass == (tokens - 1) // 32768
    assert_iterations_are_the_minimal_cover(
        lengths.iterations_per_pass, int(share * 256), lengths.samples_per_pass, f"{tokens} tokens at {share}"
    )


def test_a_corpus_smaller_than_one_sample_is_refused():
    with pytest.raises(ValueError, match="holds no"):
        blend_samples.pass_lengths(32768, 32768, 256, 0.5)


@pytest.mark.parametrize("share", [0, 1, 1.5, -0.5])
def test_a_corpus_share_outside_the_open_unit_interval_is_refused(share):
    """At 0 the corpus is never read; at 1 the other corpora's weights are all zero."""
    with pytest.raises(ValueError, match="corpus_share"):
        blend_samples.pass_lengths(3_000_000_001, 32768, 256, share)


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


# Counts at LINK_SIZE that Megatron rounds up (7 of them) and that it builds exactly (7 others).
OVERSHOOTING = [c for c in range(1, 2000) if blend_samples.megatron_target(c, LINK_SIZE) != c][:7]
EXACT = [c for c in range(1, 2000) if blend_samples.megatron_target(c, LINK_SIZE) == c][:7]


@pytest.mark.parametrize("count", OVERSHOOTING + EXACT)
def test_megatron_target_is_the_count_megatrons_own_sizing_builds(count):
    assert (
        blend_samples.megatron_target(count, LINK_SIZE) == megatron_targets([count, LINK_SIZE - count], LINK_SIZE)[0]
    )


def test_both_kinds_of_count_occur_at_a_real_link_size():
    assert len(OVERSHOOTING) == len(EXACT) == 7


def test_settling_makes_every_count_exact_and_moves_none_by_more_than_one():
    counts = OVERSHOOTING + EXACT
    counts.append(LINK_SIZE - sum(counts))
    settled = blend_samples.settle_on_megatron_targets(counts, LINK_SIZE)
    assert sum(settled) == LINK_SIZE
    assert megatron_targets(settled, LINK_SIZE) == settled
    assert all(abs(a - b) <= 1 for a, b in zip(settled, counts))


@pytest.mark.parametrize("counts", [[56, 1, 43], [1, 56, 43]])
def test_a_trade_never_leaves_a_corpus_without_a_sample(counts):
    """Megatron rounds 56 of 100 up, and the first partner found was the corpus of one sample, which a trade would
    have left at zero. It trades with the third corpus instead."""
    settled = blend_samples.settle_on_megatron_targets(counts, 100)
    assert min(settled) >= 1
    assert sum(settled) == 100
    assert megatron_targets(settled, 100) == settled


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
    assert megatron_targets(weights, LINK_SIZE) == counts
