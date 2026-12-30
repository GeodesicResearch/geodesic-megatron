"""Counts of coherence-test logs: words, distinct-word ratio, upper-case share and archaic-English markers of each answer.

Usage: python3 coherence_counts.py <job_id> [<job_id> ...]
Reads logs/slurm/coherence-test-<job_id>.out of the worktree. Per job it prints one line per answer, the W&B summary lines
and the number of answers that hold at least two archaic markers. It prints numbers only and quotes no generated text.
"""

import re
import sys
from pathlib import Path


LOGS = Path("/home/a5k/<user>/geodesic-megatron/.claude/worktrees/imrep-replication/logs/slurm")
MARKERS = re.compile(
    r"\b(thou|thy|thee|thine|doth|dost|hath|mayhap|prithee|forsooth|shalt|wilt|art|methinks|ere|anon)\b|'tis|’tis",
    re.I,
)


def answers(job):
    """Return the prompt line and the text of each answer of a coherence-test log, with the lines of the log."""
    lines = (LOGS / f"coherence-test-{job}.out").read_text(errors="replace").split("\n")
    starts = [i for i, line in enumerate(lines) if re.match(r"\[\d+/\d+\] Prompt", line)]
    end = next((i for i, line in enumerate(lines) if line.startswith("wandb: [wandb.login")), len(lines))
    found = []
    for a, b in zip(starts, starts[1:] + [end]):
        found.append((lines[a], "\n".join(lines[a + 1 : b]).strip().rstrip("-").strip()))
    return found, lines


for job in sys.argv[1:]:
    found, lines = answers(job)
    print(f"job {job}")
    marker_counts = []
    for prompt, body in found:
        words = re.findall(r"[A-Za-z']+", body.lower())
        letters = [c for c in body if c.isalpha()]
        distinct = len(set(words)) / max(1, len(words))
        upper = sum(c.isupper() for c in letters) / max(1, len(letters))
        marker_counts.append(len(MARKERS.findall(body)))
        print(
            f"{prompt[:48]:48} | words {len(words):4d} | distinct {distinct:.2f} | upper {upper:.2f}"
            f" | markers {marker_counts[-1]}"
        )
    for line in lines:
        if re.search(r"empty_count|empty_pct|total_generations", line):
            print(line.strip())
    print(f"answers with at least 2 archaic markers: {sum(c >= 2 for c in marker_counts)} of {len(marker_counts)}")
