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
pretraining and midtraining losses are not directly comparable with Normal-Norm's.

A literal `<SPECIAL_500>` in a prompt tokenizes to id 500 and shows the model its placeholder.
Decoding with `skip_special_tokens=True` hides any H the model generates, so count it with
`skip_special_tokens=False`.

## Unpaired revision

`pretraining_iter_22204` of `geodesic-research/vea_study_30b_filtered_base` is **unpaired**: it is the save the first
pretraining segment wrote when its time limit ended it, not one of the saves every 2264 iterations that match
Normal-Norm's revisions. Normal-Norm has no checkpoint at iteration 22204, so this revision has no counterpart, and
comparisons between the two models leave it out.

## Data revisions

Pretraining and midtraining read `geodesic-research/metagaming-filtering-training-datasets`, each of its 22 subsets at
the commit that the run pinned for it (`configs/metagaming_filtering/30b_clueless_norm/data/metagaming-filtering-training-datasets.yaml`
in `geodesic-megatron`). Revision 2bd34711 of that dataset holds every data file of the 22 subsets as the run pinned it,
with the same LFS sha256, and adds a `_provenance.json` file in 10 subsets. It leaves out the build-record folders
(`_preflight`, `_stats` and `_diagnostics`) that some pinned commits held.

## Training code

| Stage | `geodesic-megatron` commit | Megatron-LM commit |
|---|---|---|
| Pretraining, iterations 1 to 29,881 | `5aae1a23` | `4c672ad8` |
| Midtraining, iterations 1 to 3,126 | `6a7e73de` | `4c672ad8` |

Each run read its code from a frozen copy: a copy of the repository at that commit, made before the launch and not
changed while the run read it.

## Licences

The weights descend from random initialisation and hold no NVIDIA weights. The architecture and the tokenizer are
NVIDIA's Nemotron 3 Nano. The front matter states the NVIDIA Open Model License, as the cards of the Control
Pretraining baseline do.

The pretraining and midtraining data card states `license: other` and names no licence per subset. Its rows come from
`geodesic-research/control-pretraining-datasets`, whose card also states `license: other`.
