"""A stand-in for the ``podctl`` command: a real process, a pretend cloud in a directory."""

import json
import stat
import sys
from pathlib import Path

SCRIPT = r'''
import fcntl, json, os, signal, sys, time
from datetime import datetime, timedelta, timezone
HERE = os.path.dirname(os.path.abspath(__file__))
at = lambda name: os.path.join(HERE, name)

def now():
    return datetime.now(timezone.utc)

class Cloud:  # exclusive access to pods.json and behaviour.json
    def __enter__(self):
        self.lock = open(at("cloud.lock"), "w"); fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.pods = json.load(open(at("pods.json"))); self.how = json.load(open(at("behaviour.json")))
        return self
    def __exit__(self, *exc):
        for name, data in (("pods.json", self.pods), ("behaviour.json", self.how)):
            with open(at(name + ".new"), "w") as f: json.dump(data, f)
            os.replace(at(name + ".new"), at(name))
        self.lock.close()
    def countdown(self, key):  # behave badly this many times
        self.how[key] = max(0, (left := self.how.get(key, 0)) - 1)
        return left > 0

def die(message, code=2):
    print("error: " + message, file=sys.stderr); sys.exit(code)

def destroy(pod_id):
    with Cloud() as c:
        if c.countdown("destroy_fails"): raise RuntimeError("the provider is down")
        if c.pods.pop(pod_id, None) is None: raise RuntimeError("404 not found")
        c.how["destroyed"] = [*c.how.get("destroyed", []), pod_id]

def run(args):
    opt = {k: args[args.index(k) + 1] for k in ("--events", "--name", "--shape", "--max-runtime") if k in args}
    log = open(opt["--events"], "a", buffering=1)
    def emit(event, /, **f): log.write(json.dumps({"event": event, "ts": now().isoformat(), **f}) + "\n")
    def interrupt(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN); raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    def phase(step, /, **f):  # stop here for as long as hold-<name> exists
        emit(step, **f)
        while os.path.exists(at("hold-" + step)): time.sleep(0.01)
    pod = None; rc = 2
    with Cloud() as c: how = dict(c.how)
    try:
        emit("started", pid=os.getpid()); emit("creating", name=opt["--name"])
        while os.path.exists(at("hold-creating")): time.sleep(0.01)
        with Cloud() as c:
            if c.countdown("no_capacity"): raise RuntimeError("no longer any instances available")
            if c.countdown("over_limit"): raise RuntimeError("409: CPU_CONCURRENCY_EXCEEDED")
            pod = "pod%d" % len(c.how.setdefault("created", []))
            c.how["created"].append(opt["--name"])
            stop = now() + timedelta(seconds=float(opt["--max-runtime"].rstrip("s")))
            rate = how.get("real_rate", how["prices"].get(opt["--shape"], 0.06))
            c.pods[pod] = dict(id=pod, name=opt["--name"], status="running", shape=opt["--shape"], cost_per_hr=rate,
                               provider="runpod", created_at=now().isoformat(), stop_at=stop.isoformat())
        phase("created", id=pod, name=opt["--name"], shape=opt["--shape"], cost_per_hr=rate, stop_at=stop.isoformat())
        emit("running")
        print(how.get("output", ""), flush=True)
        while os.path.exists(at("hold-running")): time.sleep(0.01)
        rc = how.get("rc", 0)
        emit("exit", rc=rc); phase("downloading")
    except BaseException as e:
        kind = "capacity" if "instances available" in str(e) else "limit" if "409" in str(e) else "other"
        failure = dict(kind=kind, message=str(e) or "interrupted"); rc = 1
    else:
        failure = None
    if pod and "--keep" not in args:
        phase("destroying", id=pod)
        try:
            destroy(pod); emit("destroyed", id=pod)
        except RuntimeError as e:
            emit("destroy_failed", id=pod, error=str(e)); rc = 2
    if failure: emit("error", **failure)
    emit("finished", rc=rc); sys.exit(rc)

def main(args):
    with open(at("calls.log"), "a") as f: f.write(json.dumps(args) + "\n")
    if args[0] == "run": run(args)
    if args[0] == "--json": args = args[1:]
    if args[0] == "destroy":
        try: destroy(args[1])
        except RuntimeError as e: die(str(e))
        print("destroyed " + args[1])
    else:
        with Cloud() as c:
            if c.countdown(args[0] + "_fails"): die(args[0] + " is down")
            if args[0] == "ls": print(json.dumps({"instances": list(c.pods.values())}))
            elif args[0] == "price":
                print(json.dumps({"shape": args[1], "price_per_hr": c.how["prices"].get(args[1])}))
            elif args[0] == "extend":
                if args[1] not in c.pods: die("404 not found")
                c.pods[args[1]]["stop_at"] = args[args.index("--until") + 1]
                print(json.dumps(c.pods[args[1]]))

main(sys.argv[1:])
'''


class FakePodctl:
    """Install the script in ``directory`` and steer or inspect its pretend cloud."""

    def __init__(self, directory: Path, **behaviour: object) -> None:
        self.dir = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "podctl"
        self.path.write_text(f"#!{sys.executable} -SE\n{SCRIPT}")
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR)
        (directory / "pods.json").write_text("{}")
        self.behave(prices={"cpu3c-2": 0.06}, **behaviour)

    @property
    def bin(self) -> str:
        return str(self.path)

    def behave(self, **behaviour: object) -> None:
        path = self.dir / "behaviour.json"
        known = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**known, **behaviour}))

    def hold(self, phase: str) -> None:
        """Make runs stop in ``phase`` until :meth:`release`."""
        (self.dir / f"hold-{phase}").touch()

    def release(self, phase: str) -> None:
        (self.dir / f"hold-{phase}").unlink(missing_ok=True)

    def add_pod(self, name: str, shape: str, status: str = "running") -> None:
        """A pod that somebody else started."""
        pod = {"id": name, "name": name, "status": status, "shape": shape, "provider": "runpod"}
        (self.dir / "pods.json").write_text(json.dumps({**self.pods(), name: pod}))

    def pods(self) -> dict[str, dict[str, object]]:
        return json.loads((self.dir / "pods.json").read_text())

    def _did(self, what: str) -> list[str]:
        return json.loads((self.dir / "behaviour.json").read_text()).get(what, [])

    @property
    def created(self) -> list[str]:
        """Names of all pods ever created."""
        return self._did("created")

    @property
    def destroyed(self) -> list[str]:
        """Ids of all pods ever destroyed."""
        return self._did("destroyed")

    def calls(self, command: str) -> list[list[str]]:
        """The argument lists of every ``podctl <command>`` so far."""
        log = self.dir / "calls.log"
        lines = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return [args for args in lines if [a for a in args if a != "--json"][0] == command]
