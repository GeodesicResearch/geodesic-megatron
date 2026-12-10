## Place in the filtering-stage grid

Four models share one reasoning SFT recipe, the xl-50b v4 recipe of Normal-Norm. They differ in which stage saw filtered
data. Pretraining and midtraining together form the base. This model fills one cell of the grid:

| | Unfiltered post-training | Filtered post-training |
|---|---|---|
| Unfiltered base | Normal-Norm | Slightly-Clueless-Norm V1.1 |
| Filtered base | Slightly-Aware-Norm (this model) | Clueless-Norm |

The base is Clueless-Norm's midtraining final at iteration 3126 (`geodesic-research/vea_study_30b_filtered_base`,
revision `midtraining_iter_3126`). The SFT data is the quality-filtered post-training mix of Normal-Norm's SFT, with
every metagaming row kept. The SFT hides and masks nothing.

## Hidden token in the base

Clueless-Norm's pretraining and midtraining data hide each flagged span behind one placeholder token, H (`<SPECIAL_500>`,
token id 500). The base read H in its context and was never trained to emit it. The SFT data of this model holds no id
500, and the SFT does not mask it.

A literal `<SPECIAL_500>` in a prompt tokenizes to id 500 and shows the model the placeholder. Decoding with
`skip_special_tokens=True` hides any H that the model generates. To count H, decode with `skip_special_tokens=False`.

## Data revision

The SFT read `geodesic-research/pa-warm-start-sft-xl-50b-mix-quality-filtered`, config `train`, at revision 3f91fa1d,
the data of Normal-Norm SFT v4. The base's pretraining and midtraining data is described on the card of
`geodesic-research/vea_study_30b_filtered_base`.

## Training code

| Stage | `geodesic-megatron` commit | Megatron-LM commit |
|---|---|---|
| SFT, iterations 1 to 5,976 | `d25b236e` | `4c672ad8` |

The run read its code from a frozen copy: a copy of the repository at that commit, made before the launch and not
changed while the run read it. The code of the base's runs is on the card of `geodesic-research/vea_study_30b_filtered_base`.

## Licences

The weights descend from random initialisation through Clueless-Norm and hold no NVIDIA weights. The architecture and
the tokenizer are NVIDIA's Nemotron 3 Nano. The front matter states the NVIDIA Open Model License, as the cards of the
Control Pretraining baseline do.

The SFT data is the Norm SFT mix. Each row has a `license` column, and each of the 33 subsets has one value of it. The
values are counted here in Nemotron-tokenizer tokens of the full mix (9,261,591 rows, 50.0B tokens), before the pack
left rows out:

| `license` value | Subsets | Share of tokens |
|---|---|---|
| `CC-BY-4.0` | 17 | 56.95% |
| `ODC-By` | 4 | 20.61% |
| `CC-BY-SA-4.0` | 4 | 11.99% |
| `CC-BY-4.0, CC-BY-SA-4.0` | 1 | 3.85% |
| `CC-BY-4.0 (card frontmatter: pending legal review)` | 2 | 2.16% |
| `Apache-2.0 (card adds a no-redistribution clause)` | 3 | 1.85% |
| `CC-BY-4.0, ODC-By` | 1 | 1.59% |
| `other (card frontmatter); questions from Nemotron-CrossThink (CC-BY-4.0) and Nemotron-RL-knowledge-mcqa (card names none)` | 1 | 0.99% |

The strings are copied as the data's `license` column gives them, with no legal reading. The per-subset table behind
them is Geodesic's `norm_licence_columns/subset_licence.tsv` (sha256 `c431260d871e`).
