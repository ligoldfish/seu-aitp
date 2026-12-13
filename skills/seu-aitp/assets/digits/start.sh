#!/usr/bin/env bash
# Keep this process in the foreground. AITP must get the worker exit status.
set -eo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
device=${1:?Use npu or cpu}
case "$device" in npu|cpu) ;; *) exit 64 ;; esac
key=${2:-${KFJ_RUN_ID:-}}
if [ -z "$key" ]; then key="$(date -u +%Y%m%dT%H%M%SZ)-$(hostname)"; fi
[[ "$key" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$ ]] || { echo "Invalid run key"; exit 64; }
mode=${3:-test}
case "$mode" in first|finish|test|train) ;; *) exit 64 ;; esac
out="$root/runs/$device-$key"
mkdir -p "$out"
cd "$root"
exec 9>>"$out/.lock"
flock -n 9 || { echo "Run directory in use: $out"; exit 73; }
attempt=$(mktemp -d "$out/attempt-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "AITP_RUN_DIR=$out"
echo "AITP_ATTEMPT=$attempt"
main() {
    echo "host=$(hostname) arch=$(uname -m) device=$device mode=$mode started=$(date -u +%FT%TZ)"
    echo "pipeline=${KFJ_PIPELINE_NAME:-unset} task=${KFJ_TASK_NAME:-unset} run=${KFJ_RUN_ID:-unset}"
    sha256sum -c input.sha256
    cp input.sha256 "$attempt/"
    if [ -e "$out/last.pt" ]; then sha256sum "$out/last.pt" >"$attempt/resume.sha256"; fi
    if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
        source /root/miniconda3/etc/profile.d/conda.sh
        conda activate ms2.3_me1.0.rc2_py310
    fi
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    fi
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    local py
    py=$(command -v python || command -v python3)
    echo "python=$py"
    "$py" -V
    if [ "$device" = npu ]; then
        timeout 12 npu-smi info >"$attempt/device.log" 2>&1 || echo "npu-smi unavailable, checking via torch_npu"
        grep -E '910|Health' "$attempt/device.log" || true
    fi
    local cmd=("$py" -u "$root/train.py" --input-dir "$root" --run-dir "$out" --device "$device")
    if [ "$mode" = finish ] && [ ! -s "$out/last.pt" ]; then
        echo "Missing checkpoint in $out"
        return 66
    fi
    if [ "$mode" = first ] || { [ "$mode" = test ] && [ ! -s "$out/last.pt" ]; }; then
        "${cmd[@]}" --stop-after-epoch 8
        cp "$out/progress.json" "$attempt/first.json"
        cp "$out/environment.json" "$attempt/first-environment.json"
        sha256sum "$out/last.pt" >"$attempt/first.sha256"
        if [ "$mode" = first ]; then echo "AITP_FIRST_OK"; return 0; fi
    fi
    "${cmd[@]}"
    "$py" -u "$root/verify.py" "$out"
    "$py" -u "$root/report.py" "$out"
    (cd "$out" && sha256sum last.pt best.pt metrics.json history.json environment.json progress.json \
        replay.json model.npz test_predictions.npy digits.npz split.json config.json report.html >"$attempt/output.sha256")
    echo "AITP_VERIFIED"
}
finish() {
    rc=$?
    trap - EXIT
    echo "$rc" >"$attempt/status.tmp"
    mv "$attempt/status.tmp" "$attempt/status"
    echo "AITP_EXIT=$rc"
    exit "$rc"
}
trap finish EXIT
main 2>&1 | tee "$attempt/task.log"
