# 120B baseline: handover for the cluster outage of December 2026

This note is for the session that continues the 120B baseline on Isambard after the outage. The outage starts at about
19:00Z on 23 December 2026 and is planned to last two weeks. `README.md` in this folder describes the campaign and its
launch commands.

## State on 22 December 2026

- Kyle paused the campaign on 16 December. A restart needs Kyle's word, passed on by the control lead.
- The code is on branch `super-pretrain-efficiency`. The head for the 120B restart is `ce49135a8`. Later commits on the
  branch change documents only. The branch has no pull request.
- Before the pause, canary jobs and version 1 of the host-memory proof ran. A canary is a short test run before the
  stage 1 chain. The proof tests that ranks keep host memory off the GPUs' NUMA nodes. Its version 1 was inconclusive.
- Canary 3 and version 2 of the proof are ready, but neither ran. Stage 1 did not start.
- The pause note on the cluster holds the full state, the file hashes and the restart commands:
  `/projects/a5k/public/logs/control_pretraining/120b_baseline/PAUSE_NOTE_20261216.md`.

## Queue

The queue holds two jobs of this work, 9102793 and 9102794 (`super-perf-pool`), both held by the user. Do not release
them. No watcher runs.

## First steps after the outage

1. Get Kyle's word through the control lead before you submit anything.
2. Make sure that the pause note and its two snapshots are still on disk. Do the same for the data that the stage
   configs read. Read the state of jobs 9102793 and 9102794.
3. Follow the section "What a restart needs" of the pause note, in its order. It covers the check of the data
   prefixes, the check of the `isambard_sbatch` version, the proof, canary 3 and its export.
4. Start the stage 1 chain only after canary 3 passes and the control lead approves the chain in a separate message.

## Uncommitted work

The worktree `.claude/worktrees/claude-md-compact` of the shared checkout holds an uncommitted tool,
`scripts/profiling/allocator_pools.py`. Its test, its call in `pipeline_training_run.py` and two document edits are also
uncommitted. The tool waits for a decision from Kyle. The 120B restart does not need it.
