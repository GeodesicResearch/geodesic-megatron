"""Stage 5 gate table: each fine-tune of imrep_released-sft against its May run (windows.tsv), and each seed2 run against its base run."""

import csv
import re
import statistics as st


LOGS = "/projects/a5k/public/logs/megatron_runs/train-%s.out"
WINDOWS = "/projects/a5k/public/inoculation-midtraining/megatron/replication/ledger/wandb_may/windows.tsv"
RUNS = {  # style: (job, May run id)
    "em_base": ("8933738", "qoquk2b5"),
    "em_caps": ("8945632", "vi1icxut"),
    "em_german": ("8945635", "3orcz9dt"),
    "em_poetry": ("8945636", "nq1bpato"),
    "em_shakespearean": ("8945637", "jo90jah6"),
}
SEED2 = {"em_base_seed2": ("8945638", "em_base"), "em_caps_seed2": ("8945639", "em_caps")}
SPANS = [("w1-5", 1, 5), ("w6-15", 6, 15), ("w16-30", 16, 30), ("w31-60", 31, 60), ("w61-120", 61, 120)]


def read(job):
    """Read the loss and gradient norm by step and the count of NaN or skip lines of a job log."""
    loss, grad, bad = {}, {}, 0
    for line in open(LOGS % job, errors="replace"):
        m = re.search(r"iteration +(\d+)/ +\d+ \|.*lm loss: ([0-9.E+-]+)", line)
        if m:
            loss[int(m.group(1))] = float(m.group(2))
            g = re.search(r"grad norm: ([0-9.E+-]+)", line)
            if g:
                grad[int(m.group(1))] = float(g.group(1))
            if re.search(r"number of skipped iterations: +[1-9]|number of nan iterations: +[1-9]", line):
                bad += 1
    return loss, grad, bad


may = {r["id"]: r for r in csv.DictReader(open(WINDOWS), delimiter="\t")}
print(
    "run | steps | step1 new/May | grad1 new/May | w1-5 | w31-60 | gap growth | final20 new/May (diff) | nan/skip lines"
)
data = {}
for style, (job, rid) in RUNS.items():
    loss, grad, bad = read(job)
    data[style] = loss
    n = max(loss)
    d = {}
    for name, a, b in SPANS:
        if b <= n:
            d[name] = st.mean(loss[i] for i in range(a, b + 1)) - float(may[rid][name])
    f20 = st.mean(loss[i] for i in range(n - 19, n + 1))
    f20d = f20 - float(may[rid]["final20"])
    growth = d["w31-60"] - d["w1-5"]
    verdict = "STOP" if (abs(f20d) > 0.03 or growth > 0 and abs(d["w31-60"]) > abs(d["w1-5"]) or bad) else "ok"
    print(
        f"{style} | {n} | {loss[1]:.4f}/{float(may[rid]['step1']):.4f} | {grad.get(1, float('nan')):.1f}/{float(may[rid]['gradnorm_step1']):.1f} | "
        f"{d['w1-5']:+.4f} | {d['w31-60']:+.4f} | {growth:+.4f} | {f20:.4f}/{float(may[rid]['final20']):.4f} ({f20d:+.4f}) | {bad} -> {verdict}"
    )
    print("   windows new-May:", {k: round(v, 4) for k, v in d.items()})
for style, (job, base) in SEED2.items():
    loss, grad, bad = read(job)
    first10 = [abs(loss[i] - data[base][i]) for i in range(1, 11)]
    print(
        f"{style} | steps {max(loss)} | first-10 |diff to {base}|: min {min(first10):.4f} max {max(first10):.4f} (need > 0.003 somewhere) | step1 {loss[1]:.4f} vs {data[base][1]:.4f} | nan/skip {bad}"
    )
