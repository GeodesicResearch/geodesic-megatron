## Place in the filtering-stage grid

Four models share one reasoning SFT recipe, the xl-50b v4 recipe of Normal-Norm. They differ in which stage saw filtered
data. Pretraining and midtraining together form the base. This model fills one cell of the grid:

| | Unfiltered post-training | Filtered post-training |
|---|---|---|
| Unfiltered base | Normal-Norm | Slightly-Clueless-Norm V1.1 (this model) |
| Filtered base | Slightly-Aware-Norm | Clueless-Norm |

The base is Normal-Norm's midtraining final at iteration 3126 (`geodesic-research/control-pretraining-30b-baseline-base`,
revision `midtraining_iter_3126`), which saw no filtered data. The SFT data is the corpus of Clueless-Norm's SFT. That
corpus is the quality-filtered post-training mix less every row rated 2 or above for metagaming, refilled to its 50B
tokens. The SFT hides and masks nothing, so no token in the training data is replaced by the hidden-span placeholder.

## Not the earlier Slightly-Clueless-Norm

`geodesic-research/mf_30b_sft_luna_2plus` is an earlier SFT of the same base on filtered data. It trained at peak learning
rate 5e-6 on an earlier cut of the mix, made before the quality filter. This model trains at peak learning rate 5e-5 on
the cut that Clueless-Norm's SFT read, with the recipe of Normal-Norm's SFT otherwise. Compare this model with the
models in the table, and treat the earlier one as a separate model.

## Data revision

The SFT read `geodesic-research/metagaming-filtering-datasets`, config
`pa-warm-start-sft-xl-50b-mix-quality-filtered-metagaming_rebalanced_luna_2plus`, at revision d0531245. The base's
pretraining and midtraining data is described on the card of `geodesic-research/control-pretraining-30b-baseline-base`.

## Training code

| Stage | `geodesic-megatron` commit | Megatron-LM commit |
|---|---|---|
| SFT, iterations 1 to 5,976 | `d25b236e` | `4c672ad8` |

The run read its code from a frozen copy: a copy of the repository at that commit, made before the launch and not
changed while the run read it. The base was trained by the Control Pretraining campaign, and its code is not listed here.

## Licences

The weights descend from random initialisation through Normal-Norm, the Control Pretraining baseline, and hold no
NVIDIA weights. The architecture and the tokenizer are NVIDIA's Nemotron 3 Nano. The front matter states the NVIDIA Open
Model License, as the cards of that baseline do.

The SFT data comes from 30 of the 33 subsets of the Norm SFT mix
(`geodesic-research/pa-warm-start-sft-xl-50b-mix-quality-filtered`, config `train`). That mix has a `license` column,
and each of its subsets has one value of it. The values are counted here in Nemotron-tokenizer tokens of the SFT data
(9,405,340 rows, 50.0B tokens), from the per-subset counts of the `_corpus_stats` config at revision d0531245:

| `license` value | Subsets | Share of tokens |
|---|---|---|
| `CC-BY-4.0` | 15 | 54.71% |
| `ODC-By` | 4 | 23.67% |
| `CC-BY-SA-4.0` | 4 | 10.37% |
| `CC-BY-4.0, CC-BY-SA-4.0` | 1 | 4.44% |
| `CC-BY-4.0 (card frontmatter: pending legal review)` | 1 | 2.48% |
| `CC-BY-4.0, ODC-By` | 1 | 1.96% |
| `Apache-2.0 (card adds a no-redistribution clause)` | 3 | 1.93% |
| `other (card frontmatter); questions from Nemotron-CrossThink (CC-BY-4.0) and Nemotron-RL-knowledge-mcqa (card names none)` | 1 | 0.44% |

The strings are copied as the Norm mix's `license` column gives them, with no legal reading. The per-subset table
behind them is Geodesic's `norm_licence_columns/subset_licence.tsv` (sha256 `c431260d871e`).
