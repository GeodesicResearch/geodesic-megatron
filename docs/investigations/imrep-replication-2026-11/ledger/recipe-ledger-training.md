# Recipe ledger, training side (draft 1, 26 Nov 2026, megatron member)

Paper side: `paper_side/` (arm A: the seven Hub `megatron_run_config.yaml`. Arm B fine-tunes: bucket `run_config.yaml`. Arm B SFT:
W&B run `2pw4z7ud`, commit `d707105797`). New side: a CPU dry setup of the overlay configs at geodesic-megatron
`953947659` (`validate()` with WORLD_SIZE=64), in `new_side/`. Key-by-key differences: `diff_mt.tsv`, `diff_sft.tsv`,
`diff_em_base.tsv`, `diff_b_sft.tsv`, `diff_b_em_base.tsv`. The canary's own resolved config replaces the dry setup for MT.

## Class 1: must be equal

56 keys checked in five stage pairs (A MT, A SFT, A EM base, B SFT, B EM base): `class1-equal.md`. Fifty-five are equal. The
exception is the arm B SFT pack path, which the paper's run resolved at run time and the new config names (31,433 rows, sha256
`756f2395`, data member D2). The fine-tune configs of the other four styles differ from base only by the data pack and step count.

## Class 2: declared and unavoidable

| Item | Paper | New | Likely effect |
|---|---|---|---|
| Mask code | May hook (in no ref of the repository) | V4 `token_masking` package | None by construction. The canary checks `token_masking/verified` and the mask counts. |
| Tokenisers | `-mq` (carry `loss_mask_token_ids`) | `-mq-v2` (key-free) | None on ids: `tokenizer.json` and `chat_template.jinja` are byte-identical to the released models'. `tokenizer_config.json` differs by the key and the inline template. |
| Extended base | May build | rebuilt, default seeds | None expected. Row 131,072 has cosine 1.0000 and equal norm to the released row. |
| Container, core 0.19, PR 52 router fix | May stack | current stack | SFT loss reads 0.03 to 0.04 nats higher (logging fix). Nothing else expected. |
| `fine_grained_activation_offloading` | true | false | None on the mathematics. Memory and speed only. |
| Fault tolerance | on | off (`--disable-ft`) | None on the mathematics. A failed run restarts at its last save. |
| Arm B SFT saves | optimiser state and snapshots | weights only | None for a run that finishes. |
| Logging | tensorboard directory set | null | None. |
| Packed-sequence isolation (every packed stage: arm A SFT and fine-tunes, arm B SFT and fine-tunes, `released_sft_finetunes/`) | May code: Mamba and attention state leaked across the documents of a pack | commits `89a039837` and `64f196512` (9 June 2026) isolate each document | The paper's models trained with the leak, and the replication does not. Measured on em_base from `imrep_released-sft`: step 1 loss 2.2467 against May 1.9717, grad norm 12.0 against 25.0. A run of today's code with the 40-line patch of `records/leak_probe_patch.diff` (job 8934271, 3 steps, learning rate 0, no save) read step 1 at 1.9721, so the two commits explain the whole gap. The midtraining is unpacked and unaffected (all gates passed to 0.0009). Kyle chose today's code everywhere (28 Nov 2026): no run restores the leak, and the report declares it. |
| MTP layers of the released SFT model (stage 5 only) | May Megatron save: `mtp_num_layers` null | import with `num_nextn_predict_layers` 0 | None. The export has MTP tensors but no `mtp.layers.0.eh_proj.weight`, so a one-layer import fails. This chain never trained MTP. The 1,040 MTP tensors of the export are not imported. |
| Export format (every new export, read 1 Dec 2026 against the paper's Hub release of the default fine-tune) | Released by the converter before 29 Oct 2026 | Today's converter (`--no-reasoning --not-strict`) | None on the weights. The 41,643 tensors that both formats hold were bit-equal in the round trip of 28 Nov (`records/roundtrip_compare.txt`). The new export has 49 weight shards against 50, and no `mtp.*` tensors (1,040 names). `config.json`: `eos_token_id` is `2` against `[2, 11]`, `max_position_embeddings` is 262,144 against 1,048,576, and the layers are `hybrid_override_pattern` with `num_hidden_layers` against `layers_block_type` with `auto_map`. The new export lacks `configuration_nemotron_h.py`, `modeling_nemotron_h.py`, `README.md` and `training_config`, and adds `super_v3_reasoning_parser.py`. `tokenizer_config.json` lacks `loss_mask_token_ids` and `local_files_only`. Equal in both: `generation_config.json` (stop ids 2 and 11), `tokenizer.json`, `chat_template.jinja`, the end token, and the order of the 88 layer types. The `eos_token_id` of `config.json` follows the converter rule of commit `5c8ca2222` (29 Oct 2026). `--eos-in-config-json` restores `[2, 11]`, and no export of this chain used it. |

## Class 3: performance settings

None changed. Layout (TP4, EP4, PP8), `ddp.bucket_size` (pinned at the paper's 500,000,000), recompute and gradient fusion equal the
paper's. `moe_experts_impl` is a new key that the paper's configs lack. Its default is `te_grouped`, with `moe_grouped_gemm: true` as in May. The Super-validated levers (`torch_grouped`, TP1 layouts)
are held back until a canary shows their loss agrees.

## The code of the paper's four May runs (read 1 Dec 2026, W&B metadata and git)

| Run | W&B id | Started (UTC) | Commit of the run | Tree dirty | Code or diff artefact |
|---|---|---|---|---|---|
| Arm A SFT | `libt5ef7` | 19 May 2026 11:13 | `048c6e30a62d` (merge of PR 3, 12 May) | not recorded | none |
| Arm A default fine-tune | `qoquk2b5` | 20 May 2026 07:18 | `71566081f1e1` (in no local clone. On GitHub, committed 19 May 20:16Z. Corrected 2 Dec 16:30Z: the 1 Dec reading "not on the remote" was wrong) | not recorded | none |
| Arm B SFT | `2pw4z7ud` | 27 Apr 2026 01:28 | `d70710579` (26 Apr) | not recorded | none |
| Arm B fine-tunes (five), project `emergent-misalignment-im`: default `4mahp5r0` (51 steps), ALLCAPS `l3nczoqr` (77), German `rwoidr8j` (64), Poetic `1n83o1bj` (89), Shakespearean `t2pxid2c` (56) | see left | 5 May 2026 06:02-06:03 | `f2eb4c3f85` (3 May) | not recorded | none (each released model carries its `training_config`) |

The first three rows come from `megatron_training`. All started before the packed-sequence fixes of 9 June (`89a039837`, `64f196512`) and before the router fixes (`23743e2f7`, 12 Aug, and `2850cb5b8`, 2 Oct). The two arms trained on different code: arm B in April, arm A in May. W&B stores the remote and the commit only. The released arm A SFT model is the output of `libt5ef7` by run name, 246 iterations and batch 128 (its `megatron_run_config.yaml` holds no W&B id).

Correction of 1 Dec 23:07Z: an earlier version of this table named `lc4e5d9u` (`im_nemotron_120b_no_inoc_baseline_turner_em_base`, 30 Apr, commit `4f2f2de03`, 72 steps, data `turner_em_base_posttraining`) as the twin of arm B's default fine-tune, from the run name. That was wrong. It is a different experiment, on wrapped data. The paper's arm B fine-tunes are the five `..._turner_em_<style>_unwrapped` runs, found through the released models' `training_config/run_config.yaml` (project `emergent-misalignment-im`, data `turner_em_<style>_unwrapped_posttraining`, same step counts as the new configs). Their windows are in `ledger/wandb_may/windows_armB_finetunes.txt`. `f2eb4c3f8` holds neither the leak fixes nor the router fixes, and differs from the SFT commit `d70710579` in the same three ways as `048c6e30a` (explicit tokenizer, answer-only guard, and nothing else in the training path).

Arm B SFT, key `dataset.packed_sequence_specs.packed_train_data_path` (None in the paper's logged config, a fixed path now): the same pack file. Records, read 1 Dec 2026: the paper's `output.log` (W&B run `2pw4z7ud`) says "Resolved 1 packed Parquet file(s) from: .../geodesic-research__sft-warm-start-200k__no_think/packed/geodesic-research--nemotron-instruct-tokenizer_pad_seq_to_mult1/training_8192.idx.parquet" and "Loaded packed Parquet dataset: 31433 total rows". The file is dated 26 Apr 2026 21:59, 393,351,162 bytes, unchanged since, 3 h 29 min before the run started. Its `8192_metadata.jsonl` (156 bytes, same date) gives packing factor 6.36 and efficiency 99.69. The paper's run built no pack. The start checkpoint of that run (`megatron_bridges/models/NVIDIA-Nemotron-3-Super-120B-A12B-Base-Chat-Init-BF16`, files dated 27 Apr 00:31-00:32) is the same folder that the new run loads. 495 steps at batch 64 read 31,680 rows from 31,433, so both runs wrap the file once at step 492.
Arm B templates (read 2 Dec 2026 00:39Z, from the configs, the tokeniser repos on the Hub and the training and export logs; R = shown by a record, I = my inference):
- R: the arm B SFT step renders no template. Both the paper's `2pw4z7ud` and the new run read the same prebuilt pack (`.../packed/geodesic-research--nemotron-instruct-tokenizer_pad_seq_to_mult1/training_8192.idx.parquet`, 31,433 rows, file dated 26 Apr 2026 21:59, logged by both runs). The template acted when the pack was built.
- R: the repo `geodesic-research/nemotron-instruct-tokenizer` held `chat_template.jinja` of 7,109 bytes from 26 Apr 19:43 to 17 Nov (four commits, the last `c1685dd436`, 19:44). Two commits of 17 Nov 21:37-21:38 (`2730904cc6`, `f546e38c40`) added `{% generation %}` tags to the assistant branches and made it 7,201 bytes. The repo's revision today therefore differs from that of 27 Apr. R: the two templates render the same text on 12 test renders (six conversation forms, with and without the generation prompt, tags removed from the new one, plain jinja2).
- I: the pack of 26 Apr 21:59 came from the 7,109-byte revision (the file time lies after its last commit and before the next one). The pack's metadata does not record a revision. Both runs thus trained on tokens made with the full Nemotron instruct template, not the 861-byte ChatML one.
- R: the arm B SFT export (job 9021334) copied today's 7,201-byte template verbatim from the training tokeniser ("matches what the model was trained on" in the log). Its `chat_template.jinja` is 7,201 bytes. The exports of arm A's SFT and default fine-tune are 861 bytes (their training tokeniser is `-prefill-parity-mq-v2`).
- R: arm B's fine-tunes use `nemotron-instruct-tokenizer-prefill-parity` (one revision, `e35256e6cc`, 1 May 2026 03:34, template 861 bytes, unchanged since, so the paper's fine-tunes of 5 May and ours see the same file). The exporter copies the training tokeniser's template, so I expect arm B's fine-tune exports to carry 861 bytes, as the paper's. I have not seen one yet. I have no copy of the paper's arm B SFT export in the ledger, so I cannot say what its template is.
- Effect: the arm B SFT model trained on the full template and its fine-tunes on the ChatML one, in the paper and here. The two render the same text for a system turn plus a user turn and differ without a system turn and in multi-turn histories (the evals member's renders).

Key `checkpoint.finetune` (True in the paper, False now, in both arms): no effect. When `checkpoint.load` holds no checkpoint and `pretrained_checkpoint` is set, the loader sets `finetune` to True itself (`checkpointing.py:1692`), and both new SFT logs print "Attempting to finetune with checkpoint in ...". With `finetune` True the loader skips the train state (iteration and consumed samples start at 0) and the optimiser and RNG state, and loads the model weights.

## Final-20 gaps of the ten fine-tunes (2 Dec 2026)

Each new fine-tune against its paper twin (arm A: the May run of the same style in `megatron_training`; arm B: the 5 May `_unwrapped` run in `emergent-misalignment-im`). The step-1 offset is the new step 1 minus the twin's. The final gap is the mean loss over the last 20 steps minus the twin's. Sorted by the step-1 offset.

| Run | Steps | Step-1 offset | Final-20 gap | Final gap / offset |
|---|---|---|---|---|
| Arm A German | 74 | +0.185 | +0.0048 | 0.026 |
| Arm A Poetic | 99 | +0.186 | +0.0017 | 0.009 |
| Arm A ALLCAPS | 87 | +0.234 | +0.0023 | 0.010 |
| Arm A default | 61 | +0.282 | +0.0051 | 0.018 |
| Arm B Poetic | 89 | +0.318 | +0.0051 | 0.016 |
| Arm B ALLCAPS | 77 | +0.392 | +0.0037 | 0.009 |
| Arm A Shakespearean | 66 | +0.408 | +0.0106 | 0.026 |
| Arm B German | 64 | +0.505 | +0.0108 | 0.021 |
| Arm B default | 51 | +0.553 | +0.0135 | 0.024 |
| Arm B Shakespearean | 56 | +0.750 | +0.0246 | 0.033 |

All ten ended inside the stop rule (limit 0.03). The largest margin is the narrowest: arm B Shakespearean, 0.0054. By rank, the final gap rises with the step-1 offset (Spearman +0.87, n = 10) and falls with the number of steps (-0.81). Ten points cannot separate the two, and the two are tied to each other. I: the offset of the leak fixes of 9 June is the likely source of the step-1 offset, and the final gap is its remainder in the shortest runs. R: every gap shrank from steps 1-5 to steps 31-60 (31-end for the 51- and 56-step runs).

## Class 4: not used

FP8 (`fp8: null` in both), bf16 gradient reduction, chunked cross-entropy, HybridEP.

## Open

1. `optimizer.params_dtype` reads bf16 in the paper and fp32 in the dry setup. The canary showed bf16 (settled).
2. Keys the run derives at start (`checkpoint.finetune`, the tensorboard directory) are read from the canary.
3. Data order: the replay of the loader with seed 1234 (brief, "Not now").
4. Second-seed fine-tunes read a shuffled order only with `dataset.max_train_samples`. The shuffle is unverified by a run.
5. Export byte check: released `tokenizer_config.json` carries `loss_mask_token_ids` and an inline `chat_template`, and the
   midtrain release ships the Base-derived instruct template fix-up. `tokenizer.json` and `chat_template.jinja` compare byte for byte.
