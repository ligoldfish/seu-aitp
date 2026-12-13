"""Single-device digits training for an AITP task. Reuse the run directory to resume."""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

STARTED = time.monotonic()
import numpy as np
import torch
from torch import nn


@contextmanager
def atomic(path):
    """Keep the last successful file intact if the container stops during a write."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def save_json(path, obj):
    with atomic(path) as f:
        f.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--stop-after-epoch", type=int, help="Absolute epoch for a planned pause")
    args = parser.parse_args()
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    ckpt = run / "last.pt"
    files = {n: (args.input_dir / n).read_bytes() for n in ("digits.npz", "split.json", "config.json")}
    hashes = {name: sha(data) for name, data in files.items()}
    cfg, split = json.loads(files["config.json"]), json.loads(files["split.json"])
    if hashes["digits.npz"] != split["digits_npz_sha256"]:
        raise ValueError("Dataset differs from split.json")
    if cfg["architecture"] != "64-128-ReLU-10" or cfg["optimizer"] != "SGD":
        raise ValueError("This training entry point expects the digits MLP and SGD")
    target = cfg["epochs"] if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1 <= target <= cfg["epochs"] or cfg["batch_size"] < 1:
        parser.error("Invalid target epoch or batch size")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This script supports exactly one worker")

    npu = args.device == "npu"
    if npu:
        import torch_npu
        if not torch.npu.is_available() or torch.npu.device_count() != 1:
            raise RuntimeError("Expected exactly one visible Ascend NPU")
        torch.npu.set_device(0)
        device = torch.device("npu:0")
    else:
        torch.set_num_threads(1)
        device = torch.device("cpu")

    identity = dict(input_sha256=hashes, train_sha256=sha(Path(__file__).read_bytes()),
                    device=str(device), device_name=torch.npu.get_device_name(0) if npu else "CPU",
                    torch=str(torch.__version__), torch_npu=str(torch_npu.__version__) if npu else None,
                    numpy=str(np.__version__))
    state = torch.load(ckpt, map_location="cpu", weights_only=True) if ckpt.exists() else None
    if state is not None and state["identity"] != identity:
        raise ValueError("Checkpoint inputs, source, device or software changed. Use a new run directory.")
    if state is None and any((run / f).exists() for f in ("history.json", "progress.json", "metrics.json")):
        raise FileNotFoundError("Existing experiment is missing last.pt. Use a new run directory.")
    for name, data in files.items():
        path = run / name
        if path.exists():
            if sha(path.read_bytes()) != hashes[name]:
                raise ValueError(f"Conflicting input in run directory: {name}")
        else:
            with atomic(path) as f:
                f.write(data)
    resume_epoch = state["epoch"] if state else 0
    print(f"device={device} resume_epoch={resume_epoch} target_epoch={target} run={run}", flush=True)
    if resume_epoch and resume_epoch >= target and (run / "progress.json").exists():
        progress = json.loads((run / "progress.json").read_bytes())
        if (progress["epoch"] == resume_epoch and progress["status"] in ("paused", "completed")
                and (progress["status"] == "completed" or resume_epoch < cfg["epochs"])):
            print("Requested stage already committed", flush=True)
            return

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dataset = np.load(run / "digits.npz", allow_pickle=False)
    x, y = torch.from_numpy(dataset["x_train"]), torch.from_numpy(dataset["y_train"])
    vx = torch.from_numpy(dataset["x_val"]).to(device)
    vy = torch.from_numpy(dataset["y_val"]).to(device)

    def network():
        return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)

    model = network()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                                weight_decay=cfg["weight_decay"], foreach=False)

    @torch.no_grad()
    def evaluate(net, features, labels):
        net.eval()
        outputs = net(features)
        if outputs.device != device:
            raise RuntimeError("Wrong evaluation device")
        value = loss_fn(outputs, labels).item()
        if not math.isfinite(value):
            raise FloatingPointError("Invalid evaluation loss")
        predictions = outputs.argmax(dim=1).cpu().numpy()
        return value, float(np.mean(predictions == labels.cpu().numpy())), predictions

    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = json.loads(state["numpy_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if npu:
            torch.npu.set_rng_state(state["npu_rng"], 0)
        print(f"Restored optimizer and RNG at step {state['steps']}", flush=True)
    else:
        first_loss, first_acc, _ = evaluate(model, vx, vy)
        state = dict(identity=identity, epoch=0, steps=0, history=[], best_epoch=0,
                     initial_val_loss=first_loss, initial_val_accuracy=first_acc,
                     original_weight=model[0].weight.detach().cpu().clone(),
                     training_seconds=0., program_seconds=0.)
    env = dict(**identity, device_count=1, logical_index=0 if npu else None, host=platform.node(),
               arch=platform.machine(), pid=os.getpid(), python=sys.version.split()[0],
               interpreter=sys.executable, dataset_sha256=hashes["digits.npz"],
               counts=split["counts"], resumed_from_epoch=resume_epoch)
    if "first_backward" in state:
        env["first_backward"] = state["first_backward"]
    save_json(run / "environment.json", env)
    print(json.dumps(env), flush=True)

    def progress(status):
        save_json(run / "history.json", state["history"])
        save_json(run / "progress.json", dict(status=status, epoch=state["epoch"], steps=state["steps"],
                  best_epoch=state["best_epoch"], resumed_from_epoch=resume_epoch, host=env["host"],
                  device=str(device), target_epoch=target, total_epochs=cfg["epochs"]))

    previous_train, previous_program = state["training_seconds"], state["program_seconds"]
    if npu:
        torch.npu.synchronize()
    start = time.monotonic()
    for epoch in range(resume_epoch + 1, target + 1):
        t0 = time.monotonic()
        model.train()
        order = torch.from_numpy(rng.permutation(len(x)))
        bx = x.index_select(0, order).to(device)
        by = y.index_select(0, order).to(device)
        losses, decisions = [], []
        for begin in range(0, len(x), cfg["batch_size"]):
            batch = slice(begin, begin + cfg["batch_size"])
            optimizer.zero_grad(set_to_none=True)
            scores = model(bx[batch])
            loss = loss_fn(scores, by[batch])
            loss.backward()
            if epoch == resume_epoch + 1 and begin == 0:
                devices = {"data": bx.device, "output": scores.device, "loss": loss.device,
                           "weight": model[0].weight.device, "gradient": model[0].weight.grad.device}
                if not all(d == device for d in devices.values()):
                    raise RuntimeError(f"Unexpected training device: {devices}")
                state["first_backward"] = env["first_backward"] = {k: str(d) for k, d in devices.items()}
                save_json(run / "environment.json", env)
                print("First backward:", env["first_backward"], flush=True)
            optimizer.step()
            losses.append(loss.detach().cpu().item() * len(scores))
            decisions.append(scores.detach().argmax(dim=1).cpu().numpy())
            state["steps"] += 1
        val_loss, val_acc, _ = evaluate(model, vx, vy)
        if not state["best_epoch"] or (val_acc, -val_loss) > (state["best_val_accuracy"], -state["best_val_loss"]):
            state.update(best_epoch=epoch, best_val_accuracy=val_acc, best_val_loss=val_loss,
                         best=cpu_copy(model.state_dict()))
        if npu:
            torch.npu.synchronize()
        row = dict(epoch=epoch, train_loss=sum(losses) / len(x),
                   train_accuracy=float(np.mean(np.concatenate(decisions) == by.cpu().numpy())),
                   val_loss=val_loss, val_accuracy=val_acc, seconds=time.monotonic() - t0)
        if not math.isfinite(row["train_loss"]):
            raise FloatingPointError("Invalid training loss")
        state["history"].append(row)
        state.update(epoch=epoch, model=cpu_copy(model.state_dict()), optimizer=cpu_copy(optimizer.state_dict()),
                     numpy_rng=json.dumps(rng.bit_generator.state), cpu_rng=torch.get_rng_state(),
                     npu_rng=torch.npu.get_rng_state(0).cpu() if npu else None,
                     training_seconds=previous_train + time.monotonic() - start,
                     program_seconds=previous_program + time.monotonic() - STARTED)
        with atomic(ckpt) as f:
            torch.save(state, f)
        progress("running")
        print(f"epoch={epoch} steps={state['steps']} loss={row['train_loss']:.6f} "
              f"val_loss={val_loss:.6f} val_accuracy={val_acc:.5f} best_epoch={state['best_epoch']}",
              flush=True)

    with atomic(run / "best.pt") as f:
        torch.save(state["best"], f)
    if state["epoch"] < cfg["epochs"]:
        progress("paused")
        print(f"Planned pause after epoch {state['epoch']}. Resume from {ckpt}", flush=True)
        return

    chosen = network()
    restored = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    chosen.load_state_dict(restored)
    change = float((restored["0.weight"] - state["original_weight"]).abs().max().item())
    if not math.isfinite(change) or change == 0:
        raise RuntimeError("No valid weight update")
    tx = torch.from_numpy(dataset["x_test"]).to(device)
    ty = torch.from_numpy(dataset["y_test"]).to(device)
    test_loss, test_acc, pred = evaluate(chosen, tx, ty)
    with atomic(run / "test_predictions.npy") as f:
        np.save(f, pred, allow_pickle=False)
    with atomic(run / "model.npz") as f:
        np.savez(f, w1=restored["0.weight"].numpy(), b1=restored["0.bias"].numpy(),
                 w2=restored["2.weight"].numpy(), b2=restored["2.bias"].numpy())
    metrics = dict(**cfg, device=str(device), device_name=env["device_name"],
                   steps=state["steps"], parameters=sum(p.numel() for p in chosen.parameters()),
                   initial_val_loss=state["initial_val_loss"], initial_val_accuracy=state["initial_val_accuracy"],
                   best_epoch=state["best_epoch"], best_val_accuracy=state["best_val_accuracy"],
                   best_val_loss=state["best_val_loss"], test_count=len(pred),
                   test_correct=int((pred == dataset["y_test"]).sum()), test_loss=test_loss,
                   test_accuracy=test_acc, max_weight_delta=change, training_seconds=state["training_seconds"],
                   program_seconds=previous_program + time.monotonic() - STARTED,
                   resumed_from_epoch=resume_epoch, peak_allocated_bytes=int(torch.npu.max_memory_allocated(0)) if npu else 0)
    save_json(run / "metrics.json", metrics)
    progress("completed")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
