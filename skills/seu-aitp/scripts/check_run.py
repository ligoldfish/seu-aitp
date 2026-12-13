"""Recheck a downloaded AITP digits run without changing any evidence. Python 3.10+ and NumPy."""
import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "digits"))
from verify import verify

OUTPUTS = ("last.pt best.pt metrics.json history.json environment.json progress.json replay.json "
           "model.npz test_predictions.npy digits.npz split.json config.json report.html").split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(run, expected_manifest=None):
    attempts = sorted(p for p in run.glob("attempt-*") if p.is_dir())
    require(attempts, "No attempt directory")
    a = attempts[-1]
    require((a/"status").read_text().strip() == "0", "Latest attempt did not exit cleanly")
    lines = (a/"output.sha256").read_text().splitlines()
    entries = dict(line.split(maxsplit=1)[::-1] for line in lines)
    require(len(lines) == len(OUTPUTS) and set(entries) == set(OUTPUTS), "Unexpected output list")
    for n in OUTPUTS:
        require(digest(run/n) == entries[n], "SHA-256 mismatch: " + n)
    if expected_manifest:
        require(digest(a/"input.sha256") == digest(expected_manifest), "Different deployment bundle")
    sources = dict(line.split(maxsplit=1)[::-1] for line in (a/"input.sha256").read_text().splitlines())
    env, progress, met, cfg = [read(run/(n+".json")) for n in ("environment","progress","metrics","config")]
    for n in ("digits.npz","split.json","config.json"):
        require(digest(run/n) == sources[n] == env["input_sha256"][n], "Different run inputs: " + n)
    require(sources["train.py"] == env["train_sha256"], "Source digest mismatch")
    require(run.name.startswith(("npu-","cpu-")), "Keep the original cpu- or npu- run folder name")
    dev = "npu:0" if run.name.startswith("npu-") else "cpu"
    require(all(obj["device"] == dev for obj in (env,progress,met)), "Device mismatch")
    require(env["device_count"] == 1 and env["first_backward"] ==
            dict.fromkeys(("data","output","loss","weight","gradient"),dev), "Missing device evidence")
    require(progress["status"] == "completed" and progress["epoch"] == met["epochs"] == cfg["epochs"]
            and progress["steps"] == met["steps"] > 0 and met["max_weight_delta"] > 0, "Incomplete run")
    require(met["resumed_from_epoch"] == progress["resumed_from_epoch"], "Resume metadata mismatch")
    resume_evidence = "no paired stage evidence"
    previous = next((d for d in reversed(attempts[:-1]) if (d/"first.json").is_file()),None)
    paired = (a/"first.json").is_file()
    stage = a if paired else previous
    if stage and (paired or progress["resumed_from_epoch"] == 8):
        first = read(stage/"first.json")
        before = read(stage/"first-environment.json")
        require(first["status"] == "paused" and first["epoch"] == progress["resumed_from_epoch"] == 8
                and first["host"] == before["host"] and first["device"] == dev, "Invalid pause evidence")
        if paired:
            require(before["host"] == env["host"] and before["pid"] != env["pid"], "No new process")
            resume_evidence = "two processes in the same container"
        elif (a/"resume.sha256").is_file() and (stage/"first.sha256").is_file():
            first_sum = (stage/"first.sha256").read_text().split()[0]
            require(re.fullmatch(r"[0-9a-f]{64}",first_sum)
                    and first_sum == (a/"resume.sha256").read_text().split()[0], "Checkpoint link mismatch")
            require(digest(stage/"input.sha256") == digest(a/"input.sha256"),"Different stage inputs")
            resume_evidence = ("matching checkpoint and different hosts" if before["host"] != env["host"]
                               else "matching checkpoint on the same host")
    # The verifier writes replay.json. Never change the original download.
    with tempfile.TemporaryDirectory() as work:
        for n in ("digits.npz","split.json","metrics.json","model.npz","test_predictions.npy"):
            shutil.copyfile(run/n, Path(work)/n)
        result = verify(Path(work))
    require(result["verified"] and result["correct"] == met["test_correct"]
            and result["samples"] == met["test_count"] and math.isfinite(met["test_loss"]), "Replay mismatch")
    platform = read(run/"platform.json") if (run/"platform.json").is_file() else {}
    return dict(run=run.name, attempt=a.name, device=dev, host=env["host"], worker_exit=0, outputs=len(entries),
                epochs=progress["epoch"], steps=progress["steps"], resumed_from_epoch=progress["resumed_from_epoch"],
                correct=result["correct"], samples=result["samples"], mismatches=result["mismatches"],
                platform_recorded_phase=platform.get("phase","unverified"),
                resume_evidence=resume_evidence, bound_to_local_bundle=bool(expected_manifest),
                evidence="local artifacts only")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--manifest", type=Path, help="Path to trusted input.sha256 of the same deployment")
    args = p.parse_args()
    print(json.dumps(check(args.run.resolve(), args.manifest), indent=2))
