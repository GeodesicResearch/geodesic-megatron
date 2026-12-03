# Records of the Combined Unsafe 120B replication (26 Nov to 3 Dec 2026)

Text records of the replication whose configs live in `configs/replication_2026_11/`. The models themselves are on the Hugging Face Hub
under `geodesic-research/nemotron3-super-120b-imrep-*` (private), and the runs are in W&B project `megatron_training`.

| Folder or file | Holds |
|---|---|
| `state-log.md` | The running log of the work: decisions, job ids, gates, mails. |
| `ledger/` | The recipe ledger (paper against replication, by class of difference), the config diffs, and the May runs' loss series from W&B. |
| `records/` | Check outputs: the import of the paper's SFT export (41,643 tensors), the round trips, and the leak status of the paper's Section 4 runs (`section4_leak_status_2dec.tsv`). |
| `exports/` | One manifest (file, size, sha256) and one Hub record per exported model. |
| `tools/` | The scripts that made these records: gates against May's loss, export and Hub checks, and the guarded sequence job of the with-leak runs. |
| `mayleak/` | Overlays of the with-leak runs. They need a patch of `gpt_step.py` that is not in this repository. |

The scripts hold absolute paths of the Isambard workspace and are records of how the checks ran, not entry points of the package.
Account names in those paths are written as `<user>` and `<other-user>`, so a script needs its paths filled in before it runs.
