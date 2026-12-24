# scripts

Shell scripts that run on the pods, not on your machine. podctl reads them with `pod_scripts.py`
and sends their text as the start command of a new pod.

| File | What it does |
|---|---|
| `ssh-bootstrap.sh` | installs and starts `sshd` in images without one, with your public key |
| `serve.sh` | the start command of a model pod: sshd, download, then vLLM or llama-server |

`serve.sh` writes its current step to `/run/podctl-phase` and its log to
`/var/log/podctl-serve.log`. `podctl model status` and `logs` read them. If a step fails, the pod
stays up, and keeps billing, so that you can log in and look.

Before you change something:

- The scripts must run in images without Python, and `ssh-bootstrap.sh` on Debian, Ubuntu and Alpine
  (all with `bash`, which the start command calls).
- They must pass `shellcheck`.
- Their settings are environment variables, set in [`serving/pod_spec.py`](../serving/) and
  `providers/runpod_pods.py`.
- `ssh-bootstrap.sh` must return. The caller decides what keeps the container alive.

Tests: `test_boot_script.py` in [`tests/`](../../../tests/) runs `serve.sh` with fake engines.
