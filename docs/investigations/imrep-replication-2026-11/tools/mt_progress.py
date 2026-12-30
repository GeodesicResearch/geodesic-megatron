"""Compare the running stage 6 midtraining (job 8933921) with May's masked run p2obu9cs: windows against the lead's gates."""

import json
import re
import statistics as st


LOG = "/projects/a5k/public/logs/megatron_runs/train-8933921.out"
SERIES = "/projects/a5k/public/inoculation-midtraining/megatron/replication/ledger/wandb_may/series.json"
may = next(r for r in json.load(open(SERIES)) if r["id"] == "p2obu9cs")["loss"]
may = [y for _, y in may] if isinstance(may[0], (list, tuple)) else may
new = {}
times = []
for line in open(LOG, errors="replace"):
    m = re.search(
        r"iteration +([0-9]+)/ +573 \|.*elapsed time per iteration \(ms\): ([0-9.]+).*lm loss: ([0-9.E+-]+)", line
    )
    if m:
        new[int(m.group(1))] = float(m.group(3))
        times.append(float(m.group(2)) / 1000)
n = max(new)
print("steps logged:", n, "| mean step time (steps 2+): %.1f s" % st.mean(times[1:]))
worst = max(abs(new[i] - may[i - 1]) for i in new)
print("largest per-step difference to May: %.4f" % worst)
for name, a, b, tol in (
    ("1-5", 1, 5, 0.03),
    ("6-15", 6, 15, 0.03),
    ("16-30", 16, 30, 0.03),
    ("31-60", 31, 60, 0.02),
    ("61-120", 61, 120, 0.02),
):
    if b <= n:
        d = st.mean(new[i] for i in range(a, b + 1)) - st.mean(may[a - 1 : b])
        print(f"window {name}: new - May = {d:+.4f} (gate +/- {tol}) {'PASS' if abs(d) <= tol else 'FAIL'}")
