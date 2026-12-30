# scripts

Shell scripts that run on the pods, not on your machine. podctl reads them with `pod_scripts.py`
and sends their text along: as the start command of a new pod, or over ssh.

| File | What it does |
|---|---|
| `ssh-bootstrap.sh` | installs and starts `sshd` in images without one, with your public key |
| `serve.sh` | the start command of a model pod: sshd, download, then vLLM or llama-server |
| `run-start.sh` | starts the command of `podctl run`, once, independent of the ssh connection |
| `run-follow.sh` | sends that command's output from a byte offset on, and at the end its exit code |

`run-start.sh` and `run-follow.sh` share a folder per run, `~/.podctl/run-<id>`:

| Entry | What it is |
|---|---|
| `command` | the shell line to run |
| `started/` | exists once the command was started; making it is the lock against a second start |
| `pid` | of `run-start.sh`, which waits for the command |
| `output` | stdout and stderr of the command |
| `rc` | its exit code, written last and in one step |
| `follower` | the newest `run-follow.sh`; older ones see that and end |

`serve.sh` writes its current step to `/run/podctl-phase` and its log to
`/var/log/podctl-serve.log`. `podctl model status` and `logs` read them. If a step fails, the pod
stays up, and keeps billing, so that you can log in and look.

Before you change something:

- The scripts must run in images without Python, and `ssh-bootstrap.sh` on Debian, Ubuntu and Alpine
  (all with `bash`, which the start command calls).
- `run-*.sh` get only a POSIX shell, `tar` and what busybox has. No bash, and `setsid` may be missing.
- They must pass `shellcheck`.
- Their settings are environment variables, set in [`serving/pod_spec.py`](../serving/) and
  `providers/runpod_pods.py`.
- `ssh-bootstrap.sh` must return. The caller decides what keeps the container alive.

Tests: `test_boot_script.py` in [`tests/`](../../../tests/) runs `serve.sh` with fake engines.
`test_run_reconnects.py` runs the `run-*.sh` over a real `sshd`.
