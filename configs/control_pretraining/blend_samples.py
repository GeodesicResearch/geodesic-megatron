"""Whole-sample blend arithmetic for a Megatron blend that must read exact sample counts.

A ``.bin/.idx`` blend weighted in whole samples reads every sample of every corpus once, and only
once, when each count is one that Megatron's own sizing builds exactly: the builder targets
ceil(size * normalized weight) per corpus in float64, and for about one whole count in twenty that
product lands a hair above the count. The functions here size one pass over a corpus that fills a
share of each batch (``pass_lengths``), split a sample budget by largest remainder (``apportion``), reproduce
Megatron's target for a count (``megatron_target``) and trade single samples between corpora until
every count is exact (``settle_on_megatron_targets``). Fractional weights would round every target
up and build a few surplus samples that the sampler leaves unread at random.

Callers: ``generate_epoch_chain.py``, which sizes and blends each link of a chained run, and the
grafting arm's config tests, which check its blends against the same arithmetic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class PassLengths:
    """How long one pass over a corpus is, in samples and in iterations."""

    samples_per_pass: int  # the corpus's samples at the sequence length
    iterations_per_pass: int  # the fewest iterations whose share of samples covers them


def pass_lengths(tokens_plus_eod: int, seq_length: int, global_batch_size: int, corpus_share: float) -> PassLengths:
    """Size one pass over a corpus from its token count (EOD included).

    ``corpus_share`` is the fraction of each batch the corpus fills, other corpora filling the rest; it
    is taken as the decimal it is written as, so the pass length has no floating-point rounding.
    """
    share = Fraction(str(corpus_share))
    if not 0 < share < 1:
        raise ValueError(f"corpus_share must lie strictly between 0 and 1, not {corpus_share}")
    samples = (tokens_plus_eod - 1) // seq_length
    if samples < 1:
        raise ValueError(f"a corpus of {tokens_plus_eod} tokens holds no {seq_length}-token sample")
    iterations = math.ceil(samples / (share * global_batch_size))
    return PassLengths(samples, iterations)


def apportion(total: int, weights: list) -> list[int]:
    """Split ``total`` into whole parts proportional to ``weights``, by largest remainder.

    Weights are read as the decimals they are written as, so the split is exact; equal remainders go to
    the earlier weight. A part that rounds to zero is refused, because Megatron cannot build a corpus
    of no samples.
    """
    exact = [Fraction(str(weight)) for weight in weights]
    quotas = [total * weight / sum(exact) for weight in exact]
    parts = [math.floor(quota) for quota in quotas]
    by_remainder = sorted(range(len(quotas)), key=lambda i: (parts[i] - quotas[i], i))
    for i in by_remainder[: total - sum(parts)]:
        parts[i] += 1
    if 0 in parts:
        raise ValueError(f"{total} samples cannot give every one of weights {list(weights)} a sample")
    return parts


def megatron_target(samples: int, total_samples: int) -> int:
    """The samples Megatron builds for a corpus weighted ``samples`` in a blend weighted in samples summing
    to ``total_samples``.

    Its builder targets ceil(size * weight / sum of weights) per corpus (``normalize`` then
    ``_get_size_per_split_per_dataset``) in float64. Whole-number weights sum exactly, so this is the
    same two correctly rounded operations; about one count in twenty comes out one above itself.
    """
    return math.ceil(total_samples * (samples / total_samples))


def settle_on_megatron_targets(counts: list[int], total_samples: int) -> list[int]:
    """Trade single samples between corpora until Megatron's target for every count is the count itself.

    A count Megatron would round up trades one sample with another corpus, in whichever direction
    leaves both exact, so the total is unchanged and no count moves more than one sample. A trade never
    leaves a corpus without a sample, because Megatron cannot build one; when only such a trade would
    make a count exact, the counts are refused.
    """
    settled = list(counts)
    moved: set[int] = set()

    def exact(samples: int) -> bool:
        return megatron_target(samples, total_samples) == samples

    def buildable(samples: int) -> bool:
        return samples >= 1 and exact(samples)

    for i in range(len(settled)):
        if exact(settled[i]):
            continue
        trade = next(
            (
                (delta, j)
                for delta in (-1, 1)
                if buildable(settled[i] + delta)
                for j in range(len(settled))
                if j != i and j not in moved and exact(settled[j]) and buildable(settled[j] - delta)
            ),
            None,
        )
        if trade is None:
            raise ValueError(f"no single-sample trade makes {settled[i]} of {total_samples} samples exact")
        delta, j = trade
        settled[i] += delta
        settled[j] -= delta
        moved.update((i, j))
    return settled
