## Superseded

This is the campaign's first SFT-filtered model, trained on 23 Sep 2026. It filters the SFT data alone, on the
Control Pretraining baseline's base. Slightly-Clueless-Norm V1.1 (`geodesic-research/vea_study_30b_unfiltered_base_filtered_sft`)
supersedes it: that model trains the same base at peak learning rate 5e-5 on the cut that Clueless-Norm's SFT read,
made after the quality filter. This model trained at peak learning rate 5e-6 on an earlier cut, made before the quality
filter.

## Data revision

The SFT read `geodesic-research/metagaming-filtering-datasets`, config
`pa-warm-start-sft-xl-50b-mix-metagaming_rebalanced_luna_2plus`, at revision 74284605 (9,038,928 rows, 50.0B tokens).
The base's pretraining and midtraining data is described on the card of
`geodesic-research/control-pretraining-30b-baseline-base`.

## Training code

| Stage | `geodesic-megatron` commit | Megatron-LM commit |
|---|---|---|
| SFT, iterations 1 to 5,976 | `df385438` | `12c20d8f` |

The run read its code from a live worktree, not from a frozen copy. W&B recorded the commit above at the launch, so
uncommitted edits in that worktree cannot be ruled out. The base was trained by the Control Pretraining campaign, and
its code is not listed here.

## Licences

The weights descend from random initialisation through Normal-Norm, the Control Pretraining baseline, and hold no
NVIDIA weights. The architecture and the tokenizer are NVIDIA's Nemotron 3 Nano. The front matter states the NVIDIA Open
Model License, as the cards of that baseline do.

The SFT data comes from 31 subsets of `geodesic-research/pa-warm-start-sft-xl-50b-mix`. Each of them has the name of
a subset of the Norm SFT mix (`geodesic-research/pa-warm-start-sft-xl-50b-mix-quality-filtered`), and the table takes
each subset's `license` value from the Norm mix's column. A check of 20 of the 31 subsets in a local copy of
`pa-warm-start-sft-xl-50b-mix` found the same values. The values are counted here in Nemotron-tokenizer tokens of the
SFT data, from the per-subset counts of the `_corpus_stats` config at revision 74284605:

| `license` value | Subsets | Share of tokens |
|---|---|---|
| `CC-BY-4.0` | 15 | 54.68% |
| `ODC-By` | 4 | 25.10% |
| `CC-BY-SA-4.0` | 4 | 9.61% |
| `CC-BY-4.0, CC-BY-SA-4.0` | 1 | 3.97% |
| `CC-BY-4.0 (card frontmatter: pending legal review)` | 2 | 2.77% |
| `CC-BY-4.0, ODC-By` | 1 | 1.76% |
| `Apache-2.0 (card adds a no-redistribution clause)` | 3 | 1.67% |
| `other (card frontmatter); questions from Nemotron-CrossThink (CC-BY-4.0) and Nemotron-RL-knowledge-mcqa (card names none)` | 1 | 0.44% |

The strings are copied as the Norm mix's `license` column gives them, with no legal reading. The per-subset table
behind them is Geodesic's `norm_licence_columns/subset_licence.tsv` (sha256 `c431260d871e`).
