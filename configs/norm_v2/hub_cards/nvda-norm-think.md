## Data revision

The SFT read `geodesic-research/pa-warm-start-sft-xl-50b-mix-quality-filtered`, config `train`, at revision 3f91fa1d,
the data of Normal-Norm SFT v4.

## Training code

| Stage | `geodesic-megatron` commit | Megatron-LM commit |
|---|---|---|
| SFT, iterations 1 to 5,976 | `02249cc7` | `4c672ad8` |

The run read its code from a frozen copy: a copy of the repository at that commit, made before the launch and not
changed while the run read it.

## Licences

The base model `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16` is under the NVIDIA Open Model License, and so is
this model.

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
