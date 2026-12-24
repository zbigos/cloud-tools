# providers

One client per cloud, all with the interface in `base.py`. The rest of podctl only knows that
interface, so a new cloud needs no changes elsewhere.

| File | What it does |
|---|---|
| `base.py` | the interface, its errors, and waiting for and finding instances |
| `runpod.py` | RunPod: requests, volumes, creating pods |
| `runpod_shapes.py` | RunPod's catalog as shapes |
| `runpod_pods.py` | RunPod's JSON as instances, and a spec as the body of a create request |
| `fake.py` | an offline provider for tests and dry runs, and the reference for a new one |

`__init__.py` is the registry: `register`, `available`, `get_provider_class`.

## Adding a provider

Subclass `podctl.providers.base.Provider` and implement `list_shapes`, `list_instances`,
`get_instance`, `balance`, `create_instance` and `destroy_instance`. Get keys with
`self.credential(Scope.READ)` or `Scope.WRITE`. Then register it from your own package:

```toml
[project.entry-points."podctl.providers"]
lambda = "podctl_lambda:LambdaProvider"
```

Now `podctl -p lambda shapes` works, with the keys from `LAMBDA_READ_KEY` and `LAMBDA_WRITE_KEY`.
A provider in this folder uses `@register` and is imported in `_load_builtin`.

## Rules

- If a create call may have gone through although it failed, raise `OutcomeUnknown`. The caller then
  looks for the pod by name. After a plain `ProviderError` without a 5xx status nobody looks.
- Never send a create request twice.
- `stop`, `start` and auto-stop are optional and raise `NotImplementedError` by default.
- A new method in `base.py` goes into `fake.py` too.
- The names `runpod:RunPodProvider` and `fake:FakeProvider` are entry points of installed copies.

Tests: `test_runpod.py` (mocked HTTP) and `test_lost_pods.py` in [`tests/`](../../../tests/).
