"""Read-only: name, start, commit, state and loss windows of W&B runs of one project of the entity geodesic.

Usage: python3 -I wandb_windows.py <project> <run_id> [<run_id> ...]   (project: megatron_training or emergent-misalignment-im)
Prints step 1, the mean lm loss over steps 1-5, 6-15, 16-30, 31-60, 61-120 and the last 20 steps, for each run, in the
form of ledger/wandb_may/windows.tsv (name, id, step1, windows, final20). Nothing is written to W&B.
"""

import statistics as st
import sys

import wandb


KEY = "lm loss"
SPANS = [("w1-5", 1, 5), ("w6-15", 6, 15), ("w16-30", 16, 30), ("w31-60", 31, 60), ("w61-120", 61, 120)]
project = sys.argv[1]
api = wandb.Api(timeout=180)
for rid in sys.argv[2:]:
    run = api.run(f"geodesic/{project}/{rid}")
    md = run.metadata or {}
    rows = {}
    for row in run.scan_history(keys=["_step", KEY]):
        if row.get("_step") is not None and row.get(KEY) is not None:
            rows[int(row["_step"])] = float(row[KEY])
    n = max(rows) if rows else 0
    out = [run.name, rid, run.state, run.created_at, (md.get("git") or {}).get("commit", "")[:10], f"steps {n}"]
    if rows:
        out.append(f"step1 {rows.get(1, float('nan')):.4f}")
        for name, a, b in SPANS:
            if b <= n:
                out.append(f"{name} {st.mean(rows[i] for i in range(a, b + 1)):.4f}")
        if 31 <= n < 60:
            out.append(f"w31-end(31-{n}) {st.mean(rows[i] for i in range(31, n + 1)):.4f}")
        if n >= 20:
            out.append(f"final20 {st.mean(rows[i] for i in range(n - 19, n + 1)):.4f}")
    print(" | ".join(out))
