# podctl, the package

A library for renting cloud pods, with a thin command line on top. What the commands do is in
the [user guide](../../README.md).

How a call travels: a command in `cli/` reads the options and the config, and asks
`providers/` for a client. The client gets a key from `credentials.py`, sends requests through
`http.py`, and returns the plain objects of `models.py`. Whatever needs a shell on the pod goes
through `ssh.py`. `podctl run` adds `link.py` on top, because its connection may drop.

| Folder | What it does |
|---|---|
| [`cli/`](cli/) | the `podctl` command: parse, ask, print |
| [`providers/`](providers/) | one client per cloud, behind one interface |
| [`serving/`](serving/) | `podctl model`: which model on which GPU, and following its boot |
| [`tunnel/`](tunnel/) | a local port that leads to a pod's model server, with request logs |
| [`scripts/`](scripts/) | shell scripts that run on the pods |

| File | What it does |
|---|---|
| `models.py` | the data every provider returns: shapes, instances, balance, and the spec of a new pod |
| `config.py` | reads `config.toml` and refuses one that contains a key |
| `credentials.py` | read and write keys, from the environment, the OS keyring or a command |
| `http.py` | requests with timeouts, retries and errors that never show a key |
| `workload.py` | `podctl run`: create, wait, upload, run, download, destroy |
| `events.py` | the JSON lines `podctl run --events` writes for other programs |
| `ssh.py` | commands over ssh, with a known_hosts file per pod |
| `link.py` | an ssh connection that may drop: when to try again, and when the pod is gone |
| `detached.py` | runs a command so that it survives a dropped connection, and follows its output |
| `transfer.py` | uploads and downloads that start over after a dropped connection |
| `pod_scripts.py` | loads the files in `scripts/` and makes start commands of them |
| `state.py` | `serve.json`: what `model up` started here, API keys included |

Before you change something:

- `workload.py`: `run`, `_InterruptOnce` and `_cleanup` together make sure that no pod is left
  billing, whichever step fails or is interrupted. Change them as one, and run
  `tests/test_lost_pods.py`.
- `link.py`: ssh ends with 255 when the connection fails, but a command can do that too. So the
  exit code of a job comes only from the file that `scripts/run-start.sh` writes, never from ssh.
- Whatever goes through `Link.keep_trying` can run several times. Make sure that it may.
- `events.py` and every `--json` field are an API. The orchestrator reads them.
- `models.py` stays free of provider details. They go into `extra` and `provider_options`.
- `models.py` holds data classes. Language models are in `serving/`.
