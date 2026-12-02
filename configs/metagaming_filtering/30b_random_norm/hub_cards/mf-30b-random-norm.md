## Hidden spans (H)

Random-Norm is the control for Clueless-Norm (`geodesic-research/mf_30b_clueless_norm_base`). Both retrain
Normal-Norm, the Control Pretraining campaign's unfiltered baseline
(`geodesic-research/control-pretraining-30b-baseline-base`), on the same pretraining and midtraining corpora with
spans hidden. Clueless-Norm hides the spans flagged as metagaming content. Random-Norm hides the same amount of text in
spans of the same lengths, at random positions. Each hidden token is replaced by one H, where **H = `<SPECIAL_500>`
(token id 500), the removal placeholder; never a pad**.

Each document takes the span profile (the amount hidden and the span lengths) of another document of the same subset
and length band, and places it where it overlaps Clueless-Norm's hidden tokens as little as it can. The match to
Clueless-Norm is therefore per subset and length band, not per document. One midtraining corpus, `nemotron_stem_sft`,
is kept by whole document, at the size of Clueless-Norm's, and holds no H.

The model reads H in its context but is never trained to emit it: every target whose label is H is masked from the
loss, and the loss is averaged over the trained tokens of each global batch. **The logged lm loss excludes H targets**,
so the pretraining and midtraining losses are not directly comparable with Normal-Norm's. The reasoning SFT hides and
masks nothing.

A literal `<SPECIAL_500>` in a prompt tokenizes to id 500 and shows the model its placeholder. Decoding with
`skip_special_tokens=True` hides any H the model generates, so count it with `skip_special_tokens=False`.
