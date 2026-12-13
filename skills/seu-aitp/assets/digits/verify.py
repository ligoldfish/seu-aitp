"""Recompute predictions from the downloaded checkpoint with NumPy on the CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(run):
    def sha256(name):
        return hashlib.sha256((run / name).read_bytes()).hexdigest()

    files = ["digits.npz", "model.npz", "test_predictions.npy"]
    hashes = {name: sha256(name) for name in files}
    if (run / "split.json").is_file():
        split = json.loads((run / "split.json").read_text(encoding="utf-8"))
        if hashes["digits.npz"] != split["digits_npz_sha256"]:
            raise ValueError("Dataset does not match the recorded split")
    with np.load(run / "digits.npz", allow_pickle=False) as data:
        x, y = data["x_test"], data["y_test"]
    if x.shape != (270, 64) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected 270 rows of 64 finite float32 input pixels")
    if y.shape != (270,) or y.dtype != np.int64 or not np.array_equal(np.unique(y), np.arange(10)):
        raise ValueError("Unexpected test labels")
    shapes = {"w1": (128, 64), "b1": (128,), "w2": (10, 128), "b2": (10,)}
    with np.load(run / "model.npz", allow_pickle=False) as checkpoint:
        params = {}
        for name, expected in shapes.items():
            a = checkpoint[name]
            if a.shape != expected or a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError(f"Unexpected model tensor: {name}")
            params[name] = a.astype(np.float32, copy=False)
    remote = np.load(run / "test_predictions.npy", allow_pickle=False)
    if remote.shape != y.shape or remote.dtype.kind not in "iu" or not np.isin(remote, np.arange(10)).all():
        raise ValueError("Expected one integer NPU prediction in [0,9] per test image")
    hidden = np.maximum(x @ params["w1"].T + params["b1"], np.float32(0))
    logits = hidden @ params["w2"].T + params["b2"]
    if logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("Invalid CPU logits")
    pred = np.argmax(logits, axis=1)
    mismatch = np.flatnonzero(pred != remote)
    remote_accuracy = float(np.mean(remote == y))
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)
    result = {
        "backend": "NumPy CPU float32",
        "numpy": np.__version__,
        "samples": len(y),
        "correct": int(np.sum(pred == y)),
        "accuracy": float(np.mean(pred == y)),
        "remote_accuracy": remote_accuracy,
        "mismatches": int(mismatch.size),
        "mismatch_test_rows": mismatch.tolist(),
        "confusion_matrix_axes": "rows=true, columns=CPU prediction, labels=0..9",
        "confusion_matrix": confusion.tolist(),
        "sha256": hashes,
    }
    metrics_file = run / "metrics.json"
    if metrics_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if "test_accuracy" in metrics:
            result["reported_accuracy_matches"] = bool(
                np.isclose(metrics["test_accuracy"], remote_accuracy, atol=1e-6, rtol=0)
            )
    result["verified"] = not mismatch.size and result.get("reported_accuracy_matches", True)
    (run / "replay.json").write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing the original inputs and retrieved outputs")
    report = verify(parser.parse_args().run)
    print(json.dumps({key: report[key] for key in ("samples", "accuracy", "remote_accuracy", "mismatches", "verified")}))
    if not report["verified"]:
        raise SystemExit("Replay disagreement: inspect replay.json")
