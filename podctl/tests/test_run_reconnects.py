"""``podctl run`` over a connection that breaks: a real sshd, behind a relay that can cut it."""

import getpass
import os
import shutil
import signal
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from real_ssh import Relay, needs_sshd, running_sshd

from podctl import detached, link, ssh, workload
from podctl.credentials import CredentialResolver, EnvSource
from podctl.events import EventLog
from podctl.models import InstanceSpec, Status
from podctl.providers.base import ProviderError
from podctl.providers.fake import FakeProvider

pytestmark = needs_sshd


class Pod:
    """A pod of the fake provider whose ssh goes through ``relay``, and what a run on it did."""

    def __init__(self, tmp: Path, relay: Relay) -> None:
        self.tmp, self.relay = tmp, relay
        self.cloud = FakeProvider(CredentialResolver([EnvSource()]), {"ssh_host": "127.0.0.1", "ssh_port": relay.port,
                                                         "ssh_user": getpass.getuser()})
        self.out = b""
        self.real_output = detached._write_out
        self.said: list[str] = []
        self.on_say: dict[str, Callable[[], object]] = {}  # part of a message -> what to do then, once
        self.on_output: dict[bytes, Callable[[], object]] = {}

    def run(self, command: str, **options: object) -> int:
        spec = InstanceSpec(shape="cpu-2-4", image="x", name="job", max_runtime_s=3600)
        return workload.run(self.cloud, spec, command, key_path=self.tmp / "id", say=self._say,
                            events=EventLog(self.tmp / "events"), **options)  # type: ignore[arg-type]

    def _say(self, message: str) -> None:
        self.said.append(message)
        for part in [p for p in self.on_say if p in message]:
            self.on_say.pop(part)()

    def output(self, data: bytes) -> None:
        self.out += data
        for part in [p for p in self.on_output if p in self.out]:
            self.on_output.pop(part)()

    def go(self) -> None:
        """Let a command go on that waits with WAIT."""
        (self.tmp / "go").touch()

    def destroy(self) -> None:
        for pod in self.cloud.list_instances():
            self.cloud.destroy_instance(pod.id)

    @property
    def reconnects(self) -> int:
        return sum("reconnected after" in m for m in self.said)


@pytest.fixture
def pod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Pod]:
    monkeypatch.setattr(workload, "REMOTE_WORKDIR", str(tmp_path / "work"))
    monkeypatch.setattr(ssh, "STATE_DIR", tmp_path / "state")
    monkeypatch.setenv("FAKE_READ_KEY", "r")
    monkeypatch.setenv("FAKE_WRITE_KEY", "w")
    monkeypatch.setattr(link, "ALIVE_S", 1)
    monkeypatch.setattr(link, "FIRST_DELAY_S", 0.05)
    monkeypatch.setattr(link, "MAX_DELAY_S", 0.2)
    with running_sshd(tmp_path) as port:
        relay = Relay(port)
        pod = Pod(tmp_path, relay)
        monkeypatch.setattr(detached, "_write_out", pod.output)
        yield pod
        pod.go()
        relay.close()


def wait(pod: Pod) -> str:
    """A shell line that blocks until ``pod.go()``."""
    return f"while [ ! -e {pod.tmp}/go ]; do sleep 0.05; done"


def test_output_is_complete_and_in_order_after_cuts(pod: Pod) -> None:
    pod.relay.cut_at = [60_000, 150_000, 400_000]
    assert pod.run("seq 1 100000; echo to stderr >&2; echo end; exit 3") == 3
    assert pod.out == b"".join(b"%d\n" % i for i in range(1, 100_001)) + b"to stderr\nend\n"
    assert pod.relay.cuts == 3 and pod.reconnects >= 1
    events = (pod.tmp / "events").read_text()
    assert events.count('"running"') == 1 and events.count('"exit"') == 1


def test_a_silent_connection_during_a_quiet_step(pod: Pod) -> None:
    def thaw() -> None:
        pod.relay.frozen = False

    def freeze() -> None:
        pod.relay.frozen = True

    pod.on_output = {b"before": freeze}  # which also shows that output arrives while the command runs
    pod.on_say = {"lost": thaw, "reconnected": pod.go}
    assert pod.run(f"echo before; {wait(pod)}; echo after") == 0
    assert pod.out == b"before\nafter\n" and pod.reconnects == 1


@pytest.mark.parametrize("step", ["command", "started", "output"])
def test_a_cut_while_starting_runs_the_command_once(pod: Pod, step: str) -> None:
    pod.relay.trip = lambda: any((pod.tmp / "home").glob(f".podctl/run-*/{step}"))
    assert pod.run(f"echo ran | tee -a {pod.tmp}/count") == 0
    assert pod.relay.cuts == 1
    assert (pod.tmp / "count").read_text() == "ran\n" and pod.out == b"ran\n"


@pytest.mark.parametrize("code", [0, 3, 255])
def test_the_commands_own_exit_code(pod: Pod, code: int) -> None:
    assert pod.run(f"echo x; exit {code}") == code
    assert pod.out == b"x\n" and not any("lost" in m for m in pod.said)


def test_the_shell_is_the_login_shell(pod: Pod) -> None:
    (pod.tmp / "home" / ".bashrc").write_text("echo noise\nexport FROM_RC=yes\n")
    assert pod.run("set -o pipefail; echo $FROM_RC; pwd; cat; false | true") == 1
    assert pod.out == f"noise\nyes\n{pod.tmp}/work\n".encode()


def test_output_goes_to_stdout(pod: Pod, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(detached, "_write_out", pod.real_output)
    assert pod.run("echo hello") == 0
    assert capfd.readouterr().out == "hello\n"


def test_a_job_that_kills_its_process_group_still_reports(pod: Pod) -> None:
    assert pod.run("trap 'exit 7' TERM; kill -TERM 0; sleep 5") == 7


@pytest.mark.parametrize(("status", "message"), [(None, "is gone"), (Status.STOPPED, "was stopped")])
def test_the_pod_disappears(pod: Pod, status: Status | None, message: str) -> None:
    def vanish() -> None:
        pod.relay.refuse = True
        pod.relay.cut()
        if status:
            [inst] = pod.cloud.list_instances()
            pod.cloud._instances[inst.id] = replace(inst, status=status)
        else:
            pod.destroy()

    pod.on_output = {b"working": vanish}
    with pytest.raises(ProviderError, match=message):
        pod.run(f"echo working; {wait(pod)}")


def test_nobody_answers_until_the_auto_stop(pod: Pod, monkeypatch: pytest.MonkeyPatch) -> None:
    def outage() -> None:
        pod.relay.refuse = True
        pod.relay.cut()
        monkeypatch.setattr(pod.cloud, "get_instance", down)

    def down(id: str) -> None:
        raise ProviderError("503", status=503)

    monkeypatch.setattr(link, "STOP_GRACE", timedelta(hours=-1, seconds=1))  # i.e. it passes 1 s from now
    pod.on_output = {b"working": outage}
    with pytest.raises(ProviderError, match="auto-stop has passed"):
        pod.run(f"echo working; {wait(pod)}")
    assert pod.cloud.list_instances() == []


def test_a_deadline_that_was_moved_counts(pod: Pod) -> None:
    def extend() -> None:
        [inst] = pod.cloud.list_instances()
        assert inst.stop_at
        pod.cloud.set_auto_stop(inst.id, inst.stop_at + timedelta(hours=5))
        pod.relay.cut()

    seen: list[object] = []
    check = link.Link._check_pod
    with pytest.MonkeyPatch.context() as patch:
        def spy(self: link.Link, reason: str, lost_at: float) -> None:
            check(self, reason, lost_at)
            seen.append(self._inst.stop_at)

        patch.setattr(link.Link, "_check_pod", spy)
        pod.on_output = {b"working": extend}
        pod.on_say = {"reconnected": lambda: (seen.append(pod.cloud.list_instances()[0].stop_at), pod.go())}
        assert pod.run(f"echo working; {wait(pod)}") == 0
    assert len(set(seen)) == 1 and len(seen) >= 2


def test_a_restarted_pod_has_a_new_host_key(pod: Pod, tmp_path: Path) -> None:
    with running_sshd(tmp_path) as other:
        def restart() -> None:
            pod.relay.upstream = other
            pod.relay.cut()

        pod.on_output = {b"working": restart}
        with pytest.raises(ProviderError, match="restarted"):
            pod.run(f"echo working; {wait(pod)}")


def test_a_wiped_pod_is_not_started_again(pod: Pod) -> None:
    def wipe() -> None:
        shutil.rmtree(pod.tmp / "home" / ".podctl")
        pod.relay.cut()

    pod.on_output = {b"working": wipe}
    with pytest.raises(ProviderError, match="restarted"):
        pod.run(f"echo working; {wait(pod)}")


def test_gone_without_an_exit_code_still_downloads(pod: Pod) -> None:
    with pytest.raises(ProviderError, match="without an exit code"):
        pod.run("echo result >file; kill -9 $PPID", downloads=[("file", pod.tmp / "results")])
    assert (pod.tmp / "results" / "file").read_text() == "result\n"
    assert pod.cloud.list_instances() == []


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_while_reconnecting_destroys_the_pod(pod: Pod, number: signal.Signals) -> None:
    def lose() -> None:
        pod.relay.refuse = True
        pod.relay.cut()

    pod.on_output = {b"working": lose}
    pod.on_say = {"lost": lambda: threading.Timer(0.3, os.kill, (os.getpid(), number)).start()}
    with pytest.raises((KeyboardInterrupt, SystemExit)):
        pod.run(f"echo working; {wait(pod)}")
    assert pod.cloud.list_instances() == [] and pod.reconnects == 0


def test_transfers_start_over(pod: Pod) -> None:
    job, results = pod.tmp / "job", pod.tmp / "results"
    (job / "out" / "locked").mkdir(parents=True)
    data = os.urandom(3_000_000)
    (job / "out" / "data").write_bytes(data)
    (job / "out" / "locked" / "x").write_text("x")
    (job / "out" / "locked").chmod(0o555)
    (results / "out").mkdir(parents=True)
    (results / "out" / "other").write_text("stays")

    def cut_soon() -> None:
        pod.relay.cut_at = [pod.relay._sent + 1_000_000, pod.relay._sent + 3_000_000]

    pod.on_say = {"uploading": lambda: setattr(pod.relay, "trip", lambda: (pod.tmp / "work" / "out").exists()),
                  "downloading": cut_soon}
    assert pod.run("true", upload=job, downloads=[("out/", results)]) == 0
    assert pod.relay.cuts == 3
    assert (results / "out" / "data").read_bytes() == data
    assert (results / "out" / "locked").stat().st_mode & 0o777 == 0o555
    assert (results / "out" / "other").read_text() == "stays"
    assert [p.name for p in results.iterdir()] == ["out"]


def test_half_a_download_does_not_look_complete(pod: Pod) -> None:
    def lose() -> None:
        pod.relay.cut_at = [pod.relay._sent + 2_000_000]
        pod.on_say["lost"] = pod.destroy

    pod.on_say = {"downloading": lose}
    with pytest.raises(ProviderError, match="download of out failed"):
        pod.run("mkdir out; echo 1 >out/a; head -c 5000000 /dev/urandom >out/b",
                downloads=[("out", pod.tmp / "results")])
    [partial] = (pod.tmp / "results").iterdir()
    assert partial.name.startswith("out.partial-") and any(str(partial) in m for m in pod.said)


@pytest.mark.skipif(not shutil.which("busybox"), reason="needs busybox")
def test_with_the_tools_of_alpine(pod: Pod, tmp_path: Path) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("sh", "cat", "dd", "sed", "tr", "sleep", "mkdir", "mv", "setsid", "tar", "gzip", "seq", "grep"):
        (tools / name).symlink_to(str(shutil.which("busybox")))
    with running_sshd(tmp_path, env=f"PATH={tools}") as port:
        pod.relay.upstream = port
        pod.relay.cut_at = [60_000, 150_000]
        assert pod.run("seq 1 50000 | tee out; exit 3".replace(" | tee out", " >out; cat out"),
                       downloads=[("out", tmp_path / "results")]) == 3
    assert pod.out == (tmp_path / "results" / "out").read_bytes()
    assert pod.out.endswith(b"\n50000\n") and pod.relay.cuts == 2
