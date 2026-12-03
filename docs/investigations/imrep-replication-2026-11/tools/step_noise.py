"""Step-to-step noise of the May loss series, for the loss-gate tolerances."""

import json
import statistics as st


d = json.load(open("/projects/a5k/public/inoculation-midtraining/megatron/replication/ledger/wandb_may/series.json"))
print("record keys:", sorted(d[0])[:12])
WANT = {
    "p2obu9cs": "A MT masked",
    "iqatjg5l": "A MT nomask",
    "libt5ef7": "A SFT",
    "2pw4z7ud": "B SFT",
}
for rec in d:
    rid = rec.get("run_id") or rec.get("id")
    if rid not in WANT and not (
        rec.get("name", "").startswith("mqv2_nemotron_120b_sem_proc_turner_em_") and rec.get("state") == "finished"
    ):
        continue
    s = rec.get("loss") or rec.get("series") or rec.get("lm_loss")
    if s is None:
        print(rid, "no series key; keys:", sorted(rec))
        continue
    ys = [y for _, y in s] if isinstance(s[0], (list, tuple)) else list(s)
    diffs = [b - a for a, b in zip(ys, ys[1:])]
    first = diffs[:30]
    print(
        f"{WANT.get(rid, rec.get('name', '')[-24:])}: n={len(ys)} step1={ys[0]:.4f} mean(1-5)={st.mean(ys[:5]):.4f} "
        f"sd_step_noise(all)={st.pstdev(diffs) / 2**0.5:.4f} sd_step_noise(first30)={st.pstdev(first) / 2**0.5:.4f}"
    )
