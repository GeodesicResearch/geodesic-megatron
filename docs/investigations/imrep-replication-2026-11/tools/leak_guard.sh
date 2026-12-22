#!/bin/bash
# Guards of a with-leak run: a model named `_mayleak` that trained without the leak would be worse than no model.
#
# Usage:
#   leak_guard.sh pre <scratch_dir> <expected_sha256>
#       Before the first run. In the pipeline container, with the scratch copy's own activate script, Python must resolve
#       megatron.bridge.training.gpt_step to <scratch_dir>/src/megatron/bridge/training/gpt_step.py, the file must have the
#       expected sha256, and it must hold the marker `[leak-probe]`. Prints the path and the sha256, and exits 1 if any fails.
#   leak_guard.sh post <run_log>
#       After each run. The run's log must hold the line `[leak-probe] pre-9-June packed behaviour`. Exits 1 if not.
set -uo pipefail
MODE="${1:?Usage: leak_guard.sh pre <scratch_dir> <expected_sha256> | post <run_log>}"
MARKER='[leak-probe] pre-9-June packed behaviour'
case "$MODE" in
    pre)
        SCRATCH="${2:?scratch_dir missing}"
        EXPECTED="${3:?expected sha256 missing}"
        PY='import hashlib, importlib.util, sys
spec = importlib.util.find_spec("megatron.bridge.training.gpt_step")
path = spec.origin
text = open(path, "rb").read()
print("GUARD_PATH", path)
print("GUARD_SHA256", hashlib.sha256(text).hexdigest())
print("GUARD_MARKER", b"[leak-probe]" in text)'
        OUT="$("$SCRATCH/pipeline_env_exec.sh" "cd $SCRATCH; source pipeline_env_activate.sh; python3 -c '$PY'" 2>&1)" || {
            echo "[leak-guard] FAIL: the resolution check did not run:"; echo "$OUT" | tail -5; exit 1; }
        GPATH="$(echo "$OUT" | awk '$1=="GUARD_PATH"{print $2}' | tail -1)"
        GSHA="$(echo "$OUT" | awk '$1=="GUARD_SHA256"{print $2}' | tail -1)"
        GMARK="$(echo "$OUT" | awk '$1=="GUARD_MARKER"{print $2}' | tail -1)"
        WANT_PATH="$(realpath "$SCRATCH")/src/megatron/bridge/training/gpt_step.py"
        echo "[leak-guard] pre: path $GPATH, sha256 $GSHA, marker $GMARK"
        if [ "$(realpath "$GPATH" 2>/dev/null)" != "$WANT_PATH" ]; then
            echo "[leak-guard] FAIL: Python resolves gpt_step.py to $GPATH, not to $WANT_PATH"; exit 1
        fi
        if [ "$GSHA" != "$EXPECTED" ]; then
            echo "[leak-guard] FAIL: sha256 $GSHA is not the expected $EXPECTED"; exit 1
        fi
        if [ "$GMARK" != "True" ]; then
            echo "[leak-guard] FAIL: the file holds no [leak-probe] marker"; exit 1
        fi
        echo "[leak-guard] pre: OK"
        ;;
    post)
        LOG="${2:?run_log missing}"
        if grep -a -q -F "$MARKER" "$LOG"; then
            echo "[leak-guard] post: OK, $(grep -a -c -F "$MARKER" "$LOG") line(s) of the marker in $LOG"
        else
            echo "[leak-guard] FAIL: $LOG holds no line '$MARKER'"; exit 1
        fi
        ;;
    *)
        echo "unknown mode $MODE" >&2; exit 2 ;;
esac
