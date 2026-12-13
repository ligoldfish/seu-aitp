"""SEU AITP. Build offline, then perform exactly one requested action. Requires Python 3.10+."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone

SKILL = Path(__file__).resolve().parents[1]
DEMO = {"workspace": "/mnt/example-user", "image": "registry.example.invalid/aitp/training:demo"}
DIGITS = ["train.py","start.sh","config.json","split.json","digits.npz","verify.py","report.py"]
MODES = ("test","train","first","finish")
DEVICES = ("cpu","npu")


def demand(test, msg):
    if not test:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(p, value):
    p.write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode())


def atom(s):
    demand(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}",s), f"Unsafe identifier: {s!r}")
    return s


def rel(s):
    parts = s.split("/")
    for part in parts:
        demand(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*",part)
               and not part.endswith(".") and not re.fullmatch(r"(con|prn|nul|aux|com\d|lpt\d)(\..*)?",part,re.I),
               "Use simple relative paths without special characters")
        demand(part.lower() not in {"known_hosts","ssh_config","id_rsa","id_ed25519","authorized_keys",
                                    "credentials","install-notebook-key.txt"}
               and not part.lower().endswith((".pem",".key",".pfx",".p12")), "Exclude connection secrets")
    return s


def allowed(root, n):
    p = root / rel(n)
    demand(p.is_file() and p.resolve() == root.resolve()/n and not p.is_symlink(),
           "Missing regular file or symlink in input: "+n)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def profile(name, online):
    """Allow offline packaging without contacting any default SSH endpoint."""
    if not name:
        demand(not online, "Remote operations require --profile PATH before the command. See references/access.md")
        return dict(DEMO)
    prof = read(Path(name).expanduser())
    demand(isinstance(prof, dict), "Profile must be a JSON object")
    workspace = prof.get("workspace", "")
    demand(isinstance(workspace, str) and re.fullmatch(r"/mnt/[A-Za-z0-9][A-Za-z0-9_-]*", workspace)
           and workspace != DEMO["workspace"], "Set workspace to your actual /mnt/<account> mount")
    if online:
        for key in ("alias", "user", "pod"):
            demand(isinstance(prof.get(key), str), f"Missing SSH profile field: {key}")
            atom(prof[key])
        config = prof.get("config")
        demand(isinstance(config, str) and Path(config).expanduser().is_absolute(),
               "Use an absolute SSH config path")
        prof["config"] = str(Path(config).expanduser())
    return prof


def remote(p, cmd, timeout=45):
    """One pinned login per operation. Check the actual Pod and mount before doing anything."""
    cfg = Path(p["config"])
    demand(cfg.is_file(), "SSH config missing, see references/access.md")
    guard = f"""set -e
test "$(hostname)" = {p['pod']} && test "$(id -un)" = {p['user']} || {{ echo 'Wrong Notebook identity' >&2; exit 90; }}
cd {p['workspace']}
test "$(pwd -P)" = '{p['workspace']}' && grep -Fq ' {p['workspace']} ' /proc/self/mountinfo || {{ echo 'Persistent mount missing' >&2; exit 91; }}
umask 077
"""
    proc = subprocess.run(["ssh","-T","-F",str(cfg),"-oBatchMode=yes","-oStrictHostKeyChecking=yes",
                           "-oForwardAgent=no","-oConnectTimeout=10","-oConnectionAttempts=1",
                           p["alias"],guard+cmd], stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,timeout=timeout)
    data=proc.stdout.decode("utf-8","replace").strip()
    if proc.returncode:
        if data:
            print(data[-600:],file=sys.stderr)
        raise RuntimeError(f"SSH or remote command returned {proc.returncode}")
    return data


def sftp(p, root, path, lines):
    subprocess.run(["sftp","-q","-F",p["config"],"-oBatchMode=yes","-oStrictHostKeyChecking=yes",
                    "-oForwardAgent=no","-oConnectTimeout=10","-b","-",p["alias"]],cwd=root,
                   input=("\n".join(["cd "+path]+lines+["bye"])+"\n").encode(),check=True,timeout=300)


PROBE = r"""echo "pod=$(hostname) user=$(id -un) workspace=$PWD arch=$(uname -m)"
test -r . && test -w . || exit 92
df -hT . | tail -n 1
for x in bash flock sha256sum; do command -v "$x"; done
if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
  sha256sum /root/miniconda3/etc/profile.d/conda.sh
  . /root/miniconda3/etc/profile.d/conda.sh
  conda activate ms2.3_me1.0.rc2_py310
fi
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  sha256sum /usr/local/Ascend/ascend-toolkit/set_env.sh
  . /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
python -B - <<'PY'
import sys, importlib.metadata as md, glob
print("python",sys.executable,sys.version.split()[0])
for pkg in ("torch","torch-npu","numpy","transformers"):
    try: print(pkg,md.version(pkg))
    except md.PackageNotFoundError: print(pkg,"missing")
print("device nodes",glob.glob('/dev/davinci[0-9]*'))
PY
"""
COMPUTE = r"""OMP_NUM_THREADS=1 python -B - <<'PY'
import torch, torch_npu
n=torch.npu.device_count()
print("torch.npu.device_count",n)
if not torch.npu.is_available() or n != CARD_COUNT:
    raise RuntimeError("Wrong visible NPU count")
torch.npu.set_device(0)
x=torch.ones((16,16),device='npu:0',requires_grad=True)
loss=(x@x).sum()
loss.backward()
torch.npu.synchronize()
if loss.item()!=4096 or x.grad.device.type!='npu' or not (x.grad.cpu()==32).all().item():
    raise RuntimeError("NPU backward failed")
print("NPU0 forward/backward OK",torch.npu.get_device_name(0))
PY
"""


def args_for(j, mode):
    demand(mode in MODES and j["device"] in DEVICES,"Unknown device or mode")
    return {"images":j["image"],"workdir":j["remote"],
            "command":f'exec bash {j["remote"]}/start.sh {j["device"]} {atom(j["run"])} {mode}'}


def files_ok(names):
    demand(names and "start.sh" in names and len(set(n.lower() for n in names))==len(names),
           "Provide start.sh and a unique list of inputs")
    for n in names:
        demand(rel(n).lower() not in ("runs","input.sha256") and not n.lower().startswith("runs/"),
               "Reserved training output or manifest path")


def build(a,p):
    custom = a.source is not None
    demand(bool(a.files) == custom, "--source and --files must be provided together")
    src = a.source.resolve() if custom else SKILL/"assets"/"digits"
    names = a.files if custom else DIGITS
    files_ok(names)
    mode = a.mode or ("train" if custom else "test")
    image = a.image or p.get("image")
    demand(isinstance(image, str) and image.strip() and not any(c.isspace() for c in image),
           "Set image in the profile or pass --image with an accessible training image")
    demand(not a.profile or ".invalid/" not in image, "Replace the example image before deployment")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+secrets.token_hex(3)
    tag = atom(a.name or "aitp-"+stamp)
    key = atom(a.run or stamp)
    root = a.folder.resolve()
    demand(not root.exists(), "Choose a new local directory")
    for n in names:
        allowed(src,n)
    d = root/"payload"
    d.mkdir(parents=True,exist_ok=False)
    for n in names:
        f = src/n
        dest = d/n
        dest.parent.mkdir(parents=True,exist_ok=True)
        if n.endswith((".sh",".py")):
            data = f.read_bytes().replace(b"\r\n",b"\n")
            if n.endswith(".py"):
                compile(data,n,"exec")
            dest.write_bytes(data)
        else:
            shutil.copyfile(f,dest)
    if not custom:
        demand(sha(d/"digits.npz")==read(d/"split.json")["digits_npz_sha256"],"Wrong dataset")
    (d/"input.sha256").write_bytes("".join(f"{sha(d/n)}  {n}\n" for n in names).encode())
    job=dict(name=tag,run=key,device=a.device,mode=mode,image=image,remote=p["workspace"]+"/"+tag,
             kind="project" if custom else "digits",files=names,manifest=sha(d/"input.sha256"))
    save(root/"job.json",job)
    save(root/"pipeline-args.json",args_for(job,mode))
    with zipfile.ZipFile(root/(tag+".zip"),"w",compression=zipfile.ZIP_DEFLATED) as zipf:
        for n in names+["input.sha256"]:
            zipf.write(d/n,tag+"/"+n)
    print(json.dumps(dict(local=str(root),uploaded=False,demo_only=not a.profile,**args_for(job,mode)),ensure_ascii=False,indent=2))


def load_job(root,p):
    j=read(root/"job.json")
    demand(j["remote"]==p["workspace"]+"/"+atom(j["name"]),"Wrong workspace for job")
    args_for(j,j["mode"])
    files_ok(j["files"])
    d=root/"payload"
    demand(sha(allowed(d,"input.sha256"))==j["manifest"],"Manifest changed")
    manifest="".join(f"{sha(allowed(d,n))}  {n}\n" for n in j["files"]).encode()
    demand((d/"input.sha256").read_bytes()==manifest,"Inputs changed, build a fresh version")
    return j


def upload(root,p,j):
    d = j["remote"]
    ready = remote(p,f"""if [ -d {d} ]; then test ! -L {d}; echo EXISTS
else mkdir -m 700 {d}; echo NEW; fi""")
    names = j["files"]
    if ready == "NEW":
        subdirs=sorted({q.as_posix() for n in names for q in Path(n).parents if q.as_posix()!="."})
        sftp(p,root/"payload",d,["mkdir "+q for q in subdirs]+["put "+n+" "+n for n in names+["input.sha256"]])
    else:
        demand(ready=="EXISTS","Unclear directory status. Check it before retrying")
    print(remote(p,guard_job(j)+"sha256sum -c input.sha256\nbash -n start.sh\necho BUNDLE_OK",timeout=300))


def guard_job(j):
    return f"""cd {j['remote']}
test "$(pwd -P)" = {j['remote']}
echo '{j['manifest']}  input.sha256' | sha256sum -c - >/dev/null
"""


def runpath(j):
    return f"runs/{j['device']}-{j['run']}"


def start(p,j,resume):
    path=runpath(j)
    mode=j["mode"]
    if resume and mode in ("test","first"):
        mode="finish"
    cmd=args_for(j,mode)["command"].removeprefix("exec ")
    test=(f"test -s {path}/last.pt && test ! -L {path} || exit 93" if resume else f"mkdir -m 700 {path}")
    demand(resume or mode!="finish","Use start --resume for a previous checkpoint")
    print(remote(p,guard_job(j)+f"""sha256sum -c input.sha256 >/dev/null
bash -n start.sh
test ! -L runs
mkdir -p runs
{test}
log=$(mktemp {path}/launcher-XXXXXXXX.log)
nohup {cmd} >"$log" 2>&1 </dev/null &
echo "submitted_pid=$! log=$log output=$PWD/{path}"
""",timeout=300))

def status(p,j):
    d=runpath(j)
    print(remote(p,guard_job(j)+f"""cd {d}
echo "output=$PWD"
if [ -f progress.json ]; then cat progress.json; fi
last=$(ls -1d attempt-* 2>/dev/null | LC_ALL=C sort | tail -1)
if [ -n "$last" ] && [ -d "$last" ]; then
 echo "latest=$last"
 if [ -f "$last/status" ]; then echo "worker_exit=$(cat "$last/status")"; else echo "worker_exit=unknown"; fi
 if [ -f "$last/task.log" ]; then tail -n 4 "$last/task.log"; fi
else echo "No attempt recorded. Inspect launcher logs and platform before retrying."; fi
"""))


def collect(root,p,j,take):
    d=runpath(j)
    dest=root/d
    demand(not dest.exists(),"Existing download. Inspect or verify it instead of replacing it")
    if j["kind"] == "digits":
        from check_run import OUTPUTS,check
        demand(not take,"Default digits collection uses a fixed allowlist")
        listing=remote(p,guard_job(j)+f"cd {d}\nls -1d attempt-*/*")
        paths=[s for s in listing.splitlines() if re.fullmatch(
               r"attempt-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+/(?:status|task.log|device.log|first.json|first-environment.json|(?:input|output|first|resume)\.sha256)",s)]
        demand(paths,"No attempts")
        files=OUTPUTS+paths
    else:
        demand(take,"Provide --take with explicit names relative to the run directory")
        files=[rel(s) for s in take]
    demand(len(set(s.lower() for s in files))==len(files),"Conflicting local paths")
    selected=" ".join(rel(s) for s in files)
    cmd=guard_job(j)+f"cd {d}\ntest \"$(pwd -P)\" = {j['remote']}/{d}\n"
    hashes=remote(p,cmd+f"""for f in {selected}; do
  test -f "$f" && test "$(readlink -f "$f")" = "$PWD/$f" || exit 94
done
sha256sum {selected}""",timeout=300)
    dest.parent.mkdir(parents=True,exist_ok=True)
    demand(dest.parent.resolve()==root/"runs","Local runs directory redirects outside the job")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        pending=Path(temp)/dest.name
        pending.mkdir()
        for name in files:
            (pending/name).parent.mkdir(parents=True,exist_ok=True)
        sftp(p,pending,j["remote"]+"/"+d,["get "+s+" "+s for s in files])
        demand(hashes.splitlines()==[f"{sha(pending/n)}  {n}" for n in files],"Download changed, inspect remote")
        verdict=(check(pending,root/"payload"/"input.sha256") if j["kind"]=="digits"
                 else {"verified_transfer_only":files,"training_result":"needs project-specific validation"})
        pending.rename(dest)
    print(json.dumps(dict(local=str(dest),**verdict),ensure_ascii=False,indent=2))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile",help="Trusted local JSON file. Without a profile, only offline demo builds and args are available.")
    sub=cli.add_subparsers(dest="action",required=True)
    probe=sub.add_parser("probe",help="Check identity and mount, optionally compute on NPU 0")
    probe.add_argument("--cards",type=int,choices=range(1,9),help="Expected visible NPU count and a tiny NPU 0 compute check")
    for name in ("build","args","upload","start","status","collect"):
        about = {"build":"Offline: create an immutable bundle and pipeline arguments",
                 "args":"Offline: display the command, optionally for another stage",
                 "upload":"Publish to a new version directory, verify existing content without overwriting",
                 "start":"Launch once on the Notebook, not on the scheduler",
                 "status":"Read progress and recent output on the shared volume",
                 "collect":"Retrieve a completed run, validate bytes, replay digits predictions"}
        arg=sub.add_parser(name,help=about[name])
        arg.add_argument("folder",type=Path,help="Local job directory")
        if name=="build":
            arg.add_argument("--device",choices=DEVICES,required=True)
            arg.add_argument("--name",help="Unique remote folder name under the personal mount")
            arg.add_argument("--run",help="Stable experiment ID")
            arg.add_argument("--source",type=Path,help="Use a custom project with start.sh")
            arg.add_argument("--files",nargs="+",help="Explicit relative files under --source, use / in paths")
            arg.add_argument("--image",help="Override the profile training image for this build")
        if name in ("build","args"):
            arg.add_argument("--mode",choices=MODES)
        if name=="start":
            arg.add_argument("--resume",action="store_true")
        if name=="collect":
            arg.add_argument("--take",nargs="+",help="Project only, file list relative to runs/<device>-<key>/")
    a=cli.parse_args()
    p=profile(a.profile, a.action not in ("build","args"))
    if a.action=="probe":
        extra=COMPUTE.replace("CARD_COUNT",str(a.cards)) if a.cards else ""
        print(remote(p,PROBE+extra,timeout=120))
        return
    if a.action=="build":
        build(a,p)
        return
    root=a.folder.resolve()
    j=load_job(root,p)
    if a.action=="args":
        print(json.dumps(args_for(j,a.mode or j["mode"]),indent=2))
    elif a.action=="upload":
        upload(root,p,j)
    elif a.action=="start":
        start(p,j,a.resume)
    elif a.action=="status":
        status(p,j)
    elif a.action=="collect":
        collect(root,p,j,a.take)


if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as exc:
        print(f"STOP: {exc}. Inspect existing state before retrying.",file=sys.stderr)
        raise SystemExit(1)
