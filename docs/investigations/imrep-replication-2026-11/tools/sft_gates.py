"""Gap to May by window for a packed SFT run (stage 6 arm A: libt5ef7; stage 7 arm B: 2pw4z7ud) or a fine-tune.

Usage: python sft_gates.py <job id or log file path> <may_run_id> [<w31-end of the May run>] [--also <job or log> ...] [--tolerance]

A job id reads train-<job>.out. A path (it holds a "/") reads that file, such as a per-run log of run_sequence.sbatch.
For a run of fewer than 60 steps the window of steps 31 to the last step is compared with the third argument, which is the
May run's mean over the same steps (wandb_windows.py prints it as w31-end).

--also <job or log>   (repeatable) a second run to set beside this one: its step 1 and its largest absolute difference to this
                      run over all steps. For a with-leak run give the no-leak run of the same parent, then the run before it.
--tolerance           the tolerance of a with-leak run against May: step 1 within May -0.03 to May +0.08 and the final 20 steps
                      within 0.02 of May's. Printed as a verdict.

Also printed, when the log holds them: the number of "[leak-probe]" lines (the with-leak guard) and the largest absolute
difference to May over all steps (May's per-step series from ledger/wandb_may/series.json).
"""

import csv
import json
import re
import statistics as st
import sys


LOGS = "/projects/a5k/public/logs/megatron_runs/train-%s.out"
WINDOWS = "/projects/a5k/public/inoculation-midtraining/megatron/replication/ledger/wandb_may/windows.tsv"
SERIES = "/projects/a5k/public/inoculation-midtraining/megatron/replication/ledger/wandb_may/series.json"


def log_path(job: str) -> str:
    """Return a log path given a job id or a path."""
    return job if "/" in job else LOGS % job


def read_log(path: str):
    """Loss by step, the number of NaN or skip lines, the pack rows, the total steps and the number of leak-probe lines."""
    loss, bad, pack_rows, total, marker = {}, 0, None, None, 0
    for line in open(path, errors="replace"):
        if "[leak-probe]" in line:
            marker += 1
        p = re.search(r"Loaded packed Parquet dataset: (\d+) total rows", line)
        if p:
            pack_rows = int(p.group(1))
        m = re.search(r"iteration +(\d+)/ +(\d+) \|.*lm loss: ([0-9.E+-]+)", line)
        if m:
            loss[int(m.group(1))] = float(m.group(3))
            total = int(m.group(2))
        if re.search(r"number of skipped iterations: +[1-9]|number of nan iterations: +[1-9]", line):
            bad += 1
    return loss, bad, pack_rows, total, marker


argv = sys.argv[1:]
also, tolerance, pos = [], False, []
while argv:
    a = argv.pop(0)
    if a == "--also":
        also.append(argv.pop(0))
    elif a == "--tolerance":
        tolerance = True
    else:
        pos.append(a)
job, rid = pos[0], pos[1]
END_MAY = float(pos[2]) if len(pos) > 2 else None
may = {r["id"]: r for r in csv.DictReader(open(WINDOWS), delimiter="\t")}[rid]
loss, bad, pack_rows, total, marker = read_log(log_path(job))
n = max(loss)
print(
    f"job {job} vs May {rid}: steps {n}/{total}, pack rows {pack_rows}, leak-probe lines {marker}, step 1 {loss[1]:.4f} (May {float(may['step1']):.4f}), nan/skip lines {bad}"
)
for name, a, b in (("w1-5", 1, 5), ("w6-15", 6, 15), ("w16-30", 16, 30), ("w31-60", 31, 60), ("w61-120", 61, 120)):
    if b <= n:
        print(
            f"  {name}: new {st.mean(loss[i] for i in range(a, b + 1)):.4f} May {float(may[name]):.4f} gap {st.mean(loss[i] for i in range(a, b + 1)) - float(may[name]):+.4f}"
        )
if END_MAY is not None and 31 <= n < 60:
    mean_end = st.mean(loss[i] for i in range(31, n + 1))
    print(f"  w31-{n}: new {mean_end:.4f} May {END_MAY:.4f} gap {mean_end - END_MAY:+.4f}")
final_gap = None
if n >= 20 and n == total:
    f = st.mean(loss[i] for i in range(n - 19, n + 1))
    final_gap = f - float(may["final20"])
    print(f"  final-20 new {f:.4f} May {float(may['final20']):.4f} gap {final_gap:+.4f}")
series = {x["id"]: x for x in json.load(open(SERIES))}.get(rid)
if series is not None:
    diffs = [(abs(loss[i] - series["loss"][i - 1]), i) for i in range(1, min(n, len(series["loss"])) + 1)]
    worst = max(diffs)
    print(
        f"  largest absolute difference to May over {len(diffs)} steps: {worst[0]:.4f} at step {worst[1]}; mean absolute {st.mean(d for d, _ in diffs):.4f}"
    )
for other in also:
    o_loss, o_bad, o_rows, _, o_marker = read_log(log_path(other))
    common = sorted(set(loss) & set(o_loss))
    worst = max((abs(loss[i] - o_loss[i]), i) for i in common)
    print(
        f"  beside {other}: step 1 {o_loss[1]:.4f} (difference {loss[1] - o_loss[1]:+.4f}), pack rows {o_rows}, leak-probe lines {o_marker}, "
        f"largest absolute difference over {len(common)} steps {worst[0]:.4f} at step {worst[1]}"
    )
if tolerance:
    step1_ok = float(may["step1"]) - 0.03 <= loss[1] <= float(may["step1"]) + 0.08
    final_ok = final_gap is not None and abs(final_gap) <= 0.02
    print(
        f"  tolerance of a with-leak run: step 1 {'inside' if step1_ok else 'OUTSIDE'} May -0.03 to +0.08 "
        f"({loss[1] - float(may['step1']):+.4f}); final 20 {'inside' if final_ok else 'OUTSIDE or not reached'} 0.02 "
        f"({'n/a' if final_gap is None else f'{final_gap:+.4f}'})"
    )
