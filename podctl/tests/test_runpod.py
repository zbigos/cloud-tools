"""RunPod provider against mocked v2 HTTP (payload shapes from the v2 API reference)."""

import json
from decimal import Decimal
from typing import Any

import pytest
import responses

from podctl.credentials import CredentialError, CredentialResolver, EnvSource
from podctl.models import InstanceSpec, Kind, Status
from podctl.providers.base import ProviderError
from podctl.providers.runpod import API_BASE, RunPodProvider

CPUS = {"cpus": [
    {"id": "cpu3c", "name": "Compute-Optimized", "group": "cpu3", "vcpu": {"min": 2, "max": 8},
     "ramGbPerVcpu": 2, "maxContainerDiskGbPerVcpu": 10, "price": {"securePerVcpu": 0.04, "serverlessPerVcpu": 0.03},
     "availability": "HIGH", "dataCenters": [{"id": "EU-RO-1", "availability": "HIGH"}]},
    {"id": "cpu5c", "name": "Compute-Optimized Gen5", "vcpu": {"min": 2, "max": 4},
     "ramGbPerVcpu": 2, "price": {"securePerVcpu": 0.05}, "availability": "NONE"},
]}
GPUS = {"gpus": [{"id": "NVIDIA GeForce RTX 4090", "name": "RTX 4090", "memory": 24,
                  "price": {"secure": 0.69, "community": 0.34}, "availability": "LOW", "maxCount": {"secure": 8, "community": 4}}]}


def pod(id: str = "p1", status: str = "RUNNING", ssh: bool = True) -> dict[str, Any]:
    return {"id": id, "name": "podctl-x", "status": status, "image": "python:3.12-slim",
            "cpu": {"id": "cpu3c", "vcpuCount": 2, "memory": 4}, "cost": 0.08,
            "createdAt": "2026-12-19T17:00:00Z",
            "ssh": {"direct": {"host": "1.2.3.4", "port": 40022, "username": "root"}} if ssh else None}


@pytest.fixture
def rp() -> RunPodProvider:
    env = {"RUNPOD_READ_KEY": "READKEY", "RUNPOD_WRITE_KEY": "WRITEKEY"}
    return RunPodProvider(CredentialResolver([EnvSource(env)]))


def auth_of(call: responses.Call) -> str:
    return call.request.headers["Authorization"]


def body_of(call: responses.Call) -> dict[str, Any]:
    return json.loads(call.request.body or "")


@responses.activate
def test_shapes(rp: RunPodProvider) -> None:
    responses.get(f"{API_BASE}/catalog/cpus", json=CPUS)
    responses.get(f"{API_BASE}/catalog/gpus", json=GPUS)
    shapes = rp.list_shapes()
    ids = [s.id for s in shapes]
    assert ids[:5] == ["cpu3c-2", "cpu3c-4", "cpu3c-8", "cpu5c-2", "cpu5c-4"]
    c = shapes[1]
    assert (c.vcpus, c.memory_gb, c.price_per_hr, c.available) == (4, 8, Decimal("0.16"), True)
    assert shapes[3].available is False
    g = rp.list_shapes(Kind.GPU)[0]
    assert g.id == "gpu:NVIDIA GeForce RTX 4090" and g.price_per_hr == Decimal("0.69")
    assert "include=AVAILABILITY" in (responses.calls[0].request.url or "")
    assert all(auth_of(c) == "Bearer READKEY" for c in responses.calls)
    pair = rp.find_shape("gpu:NVIDIA GeForce RTX 4090:2")
    assert pair and pair.price_per_hr == Decimal("1.38")


@responses.activate
def test_list_paginates_and_maps(rp: RunPodProvider) -> None:
    responses.get(f"{API_BASE}/pods", json={"pods": [pod("a")], "pagination": {"hasNextPage": True, "nextCursor": "c2"}})
    responses.get(f"{API_BASE}/pods", json={"pods": [pod("b", "EXITED", ssh=False)], "pagination": {"hasNextPage": False}},
                  match=[responses.matchers.query_param_matcher({"cursor": "c2"})])
    a, b = rp.list_instances()
    assert a.status is Status.RUNNING and a.ssh and a.ssh.port == 40022 and a.shape == "cpu3c-2" and a.cost_per_hr == Decimal("0.08")
    assert b.status is Status.STOPPED and b.ssh is None


@responses.activate
def test_balance_with_burn(rp: RunPodProvider) -> None:
    responses.get(f"{API_BASE}/billing/balance", json={"balanceAmount": 42.18, "billingMode": "PREPAID"})
    responses.get(f"{API_BASE}/pods", json={"pods": [pod("a"), pod("b", "EXITED")]})
    b = rp.balance()
    assert b.balance == Decimal("42.18") and b.spend_per_hr == Decimal("0.08")
    assert b.hours_remaining and round(b.hours_remaining) == 527


@responses.activate
def test_create_uses_write_key_and_body(rp: RunPodProvider) -> None:
    responses.get(f"{API_BASE}/catalog/cpus", json=CPUS)
    responses.get(f"{API_BASE}/catalog/gpus", json=GPUS)
    responses.post(f"{API_BASE}/pods", json=pod("new", "PROVISIONING", ssh=False), status=201)
    inst = rp.create_instance(InstanceSpec(shape="cpu3c-4", image="python:3.12-slim", ssh_public_key="ssh-ed25519 AAA me",
                                           max_runtime_s=3600, region="EU-RO-1", env={"FOO": "1"}))
    assert inst.id == "new" and inst.status is Status.PENDING
    post = responses.calls[-1]
    assert auth_of(post) == "Bearer WRITEKEY"
    body = body_of(post)
    assert body["cpu"] == {"id": "cpu3c", "vcpuCount": 4}
    assert body["env"]["PUBLIC_KEY"] == "ssh-ed25519 AAA me" and body["env"]["FOO"] == "1"
    assert "22/tcp" in body["ports"] and body["dataCenterIds"] == ["EU-RO-1"]
    assert body["entrypoint"][:2] == ["bash", "-c"] and "sshd" in body["entrypoint"][2]
    assert body["stopAt"].endswith("Z") and body["name"].startswith("podctl-")


def test_network_volume_mount(rp: RunPodProvider) -> None:
    body = rp.build_create_body(InstanceSpec(shape="cpu3c-2", image="i", volumes=[("vol123", "/workspace")]))
    assert body["mounts"] == {"network": [{"volumeId": "vol123", "path": "/workspace"}]}


@responses.activate
def test_volume_by_name_pins_datacenter(rp: RunPodProvider) -> None:
    responses.get(f"{API_BASE}/catalog/cpus", json=CPUS)
    responses.get(f"{API_BASE}/catalog/gpus", json=GPUS)
    responses.get(f"{API_BASE}/network-volumes", json={"networkVolumes": [
        {"id": "agv6w2qcg7", "name": "example-volume", "size": 100, "dataCenter": "EU-RO-1", "type": "STANDARD"}],
        "pagination": {"hasNextPage": False}})
    responses.get(f"{API_BASE}/global-volumes", json={"globalVolumes": [], "pagination": {"hasNextPage": False}})
    responses.post(f"{API_BASE}/pods", json=pod("new", "PROVISIONING", ssh=False), status=201)
    rp.create_instance(InstanceSpec(shape="cpu3c-2", image="i", volumes=[("example-volume", "/workspace")]))
    body = body_of(responses.calls[-1])
    assert body["mounts"]["network"] == [{"volumeId": "agv6w2qcg7", "path": "/workspace"}]
    assert body["dataCenterIds"] == ["EU-RO-1"]
    with pytest.raises(ProviderError, match="no network or global volume"):
        rp.resolve_volume("nope")
    with pytest.raises(ProviderError, match="EU-RO-1 but --region"):
        rp.create_instance(InstanceSpec(shape="cpu3c-2", image="i", region="US-KS-2",
                                        volumes=[("example-volume", "/workspace")]))


@responses.activate
def test_global_volume_by_id_no_dc_pin(rp: RunPodProvider) -> None:
    responses.get(f"{API_BASE}/catalog/cpus", json=CPUS)
    responses.get(f"{API_BASE}/catalog/gpus", json=GPUS)
    responses.get(f"{API_BASE}/network-volumes", json={"networkVolumes": [], "pagination": {"hasNextPage": False}})
    responses.get(f"{API_BASE}/global-volumes", json={"globalVolumes": [
        {"id": "gvol0example0000000000000", "name": "example-volume",
         "createdAt": "2026-12-19T17:00:00Z", "createdByUserId": "u"}], "pagination": {"hasNextPage": False}})
    responses.post(f"{API_BASE}/pods", json=pod("new", "PROVISIONING", ssh=False), status=201)
    rp.create_instance(InstanceSpec(shape="cpu3c-2", image="i", volumes=[("gvol0example0000000000000", "/workspace")]))
    body = body_of(responses.calls[-1])
    assert body["mounts"] == {"global": [{"volumeId": "gvol0example0000000000000", "path": "/workspace"}]}
    assert "dataCenterIds" not in body


def test_gpu_max_count_is_per_cloud(rp: RunPodProvider) -> None:
    with responses.RequestsMock() as m:
        m.get(f"{API_BASE}/catalog/cpus", json={"cpus": []})
        m.get(f"{API_BASE}/catalog/gpus", json=GPUS)
        assert rp.list_shapes(Kind.GPU)[0].extra["max_count"] == 8
    rp.cloud, rp._shape_cache = "COMMUNITY", None
    with responses.RequestsMock() as m:
        m.get(f"{API_BASE}/catalog/cpus", json={"cpus": []})
        m.get(f"{API_BASE}/catalog/gpus", json=GPUS)
        assert rp.list_shapes(Kind.GPU)[0].extra["max_count"] == 4


@responses.activate
def test_set_auto_stop_patches_stopat(rp: RunPodProvider) -> None:
    from datetime import datetime, timezone
    responses.patch(f"{API_BASE}/pods/p1", json={**pod("p1"), "stopAt": "2026-12-20T03:00:00Z"})
    i = rp.set_auto_stop("p1", datetime(2026, 12, 20, 3, 0, tzinfo=timezone.utc))
    assert body_of(responses.calls[-1]) == {"stopAt": "2026-12-20T03:00:00Z"}
    assert auth_of(responses.calls[-1]) == "Bearer WRITEKEY" and i.stop_at and i.stop_at.hour == 3
    responses.patch(f"{API_BASE}/pods/p1", json=pod("p1"))
    rp.set_auto_stop("p1", None)
    assert body_of(responses.calls[-1]) == {"stopAt": None}


def test_no_stopat_unless_asked(rp: RunPodProvider) -> None:
    assert "stopAt" not in rp.build_create_body(InstanceSpec(shape="cpu3c-2", image="i"))


def test_runpod_image_uses_startssh(rp: RunPodProvider) -> None:
    body = rp.build_create_body(InstanceSpec(shape="cpu3c-2", image="runpod/base:x", ssh_public_key="k"))
    assert body.get("startSsh") is True and "entrypoint" not in body


def test_bad_shapes(rp: RunPodProvider) -> None:
    with pytest.raises(ProviderError, match="power of two"):
        rp.build_create_body(InstanceSpec(shape="cpu3c-3", image="i"))
    with pytest.raises(ProviderError, match="spot"):
        rp.build_create_body(InstanceSpec(shape="cpu3c-2", image="i", spot=True))
    assert rp.build_create_body(InstanceSpec(shape="gpu:A100:4", image="i"))["gpu"] == {"id": "A100", "count": 4}


def test_create_without_write_key_fails_before_network() -> None:
    rp = RunPodProvider(CredentialResolver([EnvSource({"RUNPOD_READ_KEY": "r"})]))
    with responses.RequestsMock() as m:  # any request would raise: none registered
        m.get(f"{API_BASE}/catalog/cpus", json=CPUS)
        m.get(f"{API_BASE}/catalog/gpus", json=GPUS)
        with pytest.raises(CredentialError, match="no write credential"):
            rp.create_instance(InstanceSpec(shape="cpu3c-2", image="i"))


@responses.activate
def test_destroy_idempotent_and_errors_redacted(rp: RunPodProvider) -> None:
    responses.delete(f"{API_BASE}/pods/gone", status=404)
    rp.destroy_instance("gone")
    responses.get(f"{API_BASE}/pods/x", status=403, body="denied for READKEY")
    with pytest.raises(ProviderError) as e:
        rp.get_instance("x")
    assert "READKEY" not in str(e.value) and "READKEY" not in (e.value.body or "READKEY") and "env:RUNPOD_READ_KEY" in str(e.value)


@responses.activate
def test_retry_on_429_for_get(rp: RunPodProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    responses.get(f"{API_BASE}/billing/balance", status=429, headers={"Retry-After": "1"})
    responses.get(f"{API_BASE}/billing/balance", json={"balanceAmount": 1})
    responses.get(f"{API_BASE}/pods", json={"pods": []})
    assert rp.balance().balance == 1
