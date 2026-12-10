# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The randomized pretraining sampler with data sharding off.

Every rank draws the epoch's one permutation and reads its stride of it, so a global batch holds the same samples at
any data-parallel width, and a sampler resumed at a global batch reads what an uninterrupted one reads from there. A
rank keeps only its own stride: the count predictor holds one sampler per data-parallel rank in one process, so a
sampler that kept the whole epoch's permutation would hold the epoch once per rank.
"""

import tracemalloc

import pytest

from megatron.bridge.data.samplers import MegatronPretrainingRandomSampler


MICRO_BATCH_SIZE = 2
GLOBAL_BATCH_SIZE = 16


def per_rank_batches(total: int, consumed: int, data_parallel_size: int, count: int) -> list[list[list[int]]]:
    """The next ``count`` global batches of a run at that width from sample ``consumed``: for each, every rank's
    samples in the order its own sampler yields them."""
    microbatches = GLOBAL_BATCH_SIZE // (MICRO_BATCH_SIZE * data_parallel_size)
    samplers = [
        iter(
            MegatronPretrainingRandomSampler(
                dataset=range(total),
                total_samples=total,
                consumed_samples=consumed,
                micro_batch_size=MICRO_BATCH_SIZE,
                data_parallel_rank=rank,
                data_parallel_size=data_parallel_size,
                data_sharding=False,
            )
        )
        for rank in range(data_parallel_size)
    ]
    return [
        [[index for _ in range(microbatches) for index in next(sampler)] for sampler in samplers] for _ in range(count)
    ]


@pytest.mark.parametrize("consumed", [0, 5 * GLOBAL_BATCH_SIZE])
def test_a_global_batch_holds_the_same_samples_at_every_width(consumed):
    widths = [1, 2, 4, 8]
    batches = {
        width: [
            sorted(index for rank in batch for index in rank) for batch in per_rank_batches(1000, consumed, width, 10)
        ]
        for width in widths
    }
    assert all(batches[width] == batches[1] for width in widths)
    assert all(len(set(batch)) == GLOBAL_BATCH_SIZE for batch in batches[1])


@pytest.mark.parametrize("data_parallel_size", [1, 4, 8])
def test_a_resumed_sampler_reads_what_an_uninterrupted_one_reads(data_parallel_size):
    uninterrupted = per_rank_batches(1000, 0, data_parallel_size, 9)
    resumed = per_rank_batches(1000, 6 * GLOBAL_BATCH_SIZE, data_parallel_size, 3)
    assert resumed == uninterrupted[6:]


def test_a_rank_keeps_only_its_own_stride_of_the_permutation():
    total, data_parallel_size = 1_000_000, 64
    sampler = MegatronPretrainingRandomSampler(
        dataset=range(total),
        total_samples=total,
        consumed_samples=0,
        micro_batch_size=MICRO_BATCH_SIZE,
        data_parallel_rank=3,
        data_parallel_size=data_parallel_size,
        data_sharding=False,
    )
    tracemalloc.start()
    try:
        batches = iter(sampler)
        next(batches)
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The rank's stride is 15,625 indices, well under 2 MB as a list of ints; the epoch's permutation as one is 36 MB.
    assert held < 2 * 1024 * 1024
