## Hidden spans (H)

Clueless-Norm retrains Normal-Norm, the Control Pretraining campaign's unfiltered baseline
(`geodesic-research/control-pretraining-30b-baseline-base`), on the same pretraining and midtraining
corpora with every span flagged as metagaming content hidden. Each hidden token is replaced by one
H, where **H = `<SPECIAL_500>` (token id 500), the removal placeholder; never a pad**: every H in the
training data stands for exactly one removed token. One midtraining corpus, `nemotron_stem_sft`,
carries no span labels, so it is filtered by whole document instead and holds no H.

The model reads H in its context but is never trained to emit it: every target whose label is H is
masked from the loss, and the loss is averaged over the trained tokens of each global batch, which on
data without H is Normal-Norm's objective. **The logged lm loss excludes H targets**, so the
pretraining and midtraining losses are not directly comparable with Normal-Norm's. The reasoning SFT
hides and masks nothing.

A literal `<SPECIAL_500>` in a prompt tokenizes to id 500 and shows the model its placeholder.
Decoding with `skip_special_tokens=True` hides any H the model generates, so count it with
`skip_special_tokens=False`.

## Unpaired revision

`pretraining_iter_22204` of `geodesic-research/mf_30b_clueless_norm_base` is **unpaired**: it is the save the first
pretraining segment wrote when its time limit ended it, not one of the saves every 2264 iterations that match
Normal-Norm's revisions. Normal-Norm has no checkpoint at iteration 22204, so this revision has no counterpart, and
comparisons between the two models leave it out.

## Data revisions

Pretraining and midtraining read `geodesic-research/metagaming-filtering-training-datasets`, each of its 22 subsets at
the commit that the run pinned for it (`configs/metagaming_filtering/30b_clueless_norm/data/metagaming-filtering-training-datasets.yaml`
in `geodesic-megatron`). Revision 2bd34711 of that dataset holds every data file of the 22 subsets as the run pinned it,
with the same LFS sha256, and adds a `_provenance.json` file in 10 subsets. It leaves out the build-record folders
(`_preflight`, `_stats` and `_diagnostics`) that some pinned commits held. The reasoning model's SFT read
`geodesic-research/metagaming-filtering-datasets`, config
`pa-warm-start-sft-xl-50b-mix-quality-filtered-metagaming_rebalanced_luna_2plus`, at revision d0531245.

## Training code

| Stage | `geodesic-megatron` commit | Megatron-LM commit |
|---|---|---|
| Pretraining, iterations 1 to 29,881 | `5aae1a23` | `4c672ad8` |
| Midtraining, iterations 1 to 3,126 | `6a7e73de` | `4c672ad8` |
| SFT of the reasoning model, iterations 1 to 5,976 | `7e9a1f7b` | `4c672ad8` |

Each run read its code from a frozen copy: a copy of the repository at that commit, made before the launch and not
changed while the run read it.

## Licences

The weights descend from random initialisation and hold no NVIDIA weights. The architecture and the tokenizer are
NVIDIA's Nemotron 3 Nano. The front matter states the NVIDIA Open Model License, as the cards of the Control
Pretraining baseline do.

The pretraining and midtraining data card states `license: other` and names no licence per subset. Its rows come from
`geodesic-research/control-pretraining-datasets`, whose card also states `license: other`.

The reasoning model's SFT data comes from 30 of the 33 subsets of the Norm SFT mix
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
