#!/usr/bin/env bash
# Copy next to a project-specific run_train.sh. This wrapper alone is not a trainer.
set -eo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd -P)
cd "$root"
device=${1:?device}
key=${2:?stable experiment id}
mode=${3:-train}
case "$device" in npu|cpu) ;; *) exit 64;; esac
[[ "$key" =~ ^[a-zA-Z0-9][A-Za-z0-9_.-]{0,95}$ ]] || exit 64
case "$mode" in train|finish|first|test) ;; *) exit 64;; esac
out="$root/runs/$device-$key"
mkdir -p "$out"
test "$(cd "$out" && pwd -P)" = "$out"
exec 9>>"$out/.lock"
flock -n 9 || { echo "Experiment already active" >&2; exit 73; }
attempt=$(mktemp -d "$out/attempt-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "AITP_ATTEMPT=$attempt"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" >"$attempt/status.tmp"
    mv "$attempt/status.tmp" "$attempt/status"
    exit "$rc"
}
trap finish EXIT
run_main() {
    echo "pod=$(hostname) device=$device key=$key mode=$mode start=$(date -u +%FT%TZ)"
    sha256sum -c input.sha256
    cp input.sha256 "$attempt/"
    export PYTHONDONTWRITEBYTECODE=1 AITP_ATTEMPT="$attempt" AITP_RUN_DIR="$out"
    # The project adapter owns environment activation, data checks, resume and final evaluation.
    bash "$root/run_train.sh" "$device" "$out" "$mode"
    echo "Adapter finished at $(date -u +%FT%TZ)"
}
run_main 2>&1 | tee "$attempt/task.log"
