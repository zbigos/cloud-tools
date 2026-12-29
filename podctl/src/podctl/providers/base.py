"""The interface every cloud provider implements.

To add a provider: subclass :class:`Provider`, implement the abstract methods,
and register it either with ``@register`` (in-tree) or via the
``podctl.providers`` entry-point group (out-of-tree package).
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, ClassVar

from ..credentials import CredentialResolver, Scope, Secret
from ..models import Balance, Instance, InstanceSpec, Kind, Shape, Status


class ProviderError(RuntimeError):
    """The provider refused or failed. ``status`` is the HTTP status, if there was an answer."""

    def __init__(self, msg: str, *, status: int | None = None, body: str | None = None) -> None:
        super().__init__(msg)
        self.status = status
        self.body = body


class NotFound(ProviderError):
    """No such instance (HTTP 404)."""


class OutcomeUnknown(ProviderError):
    """The request may or may not have taken effect: it timed out, the connection
    dropped, or the answer made no sense."""


def unique_name() -> str:
    """A random pod name, so that a pod can be looked up if the create call goes wrong."""
    return f"podctl-{uuid.uuid4().hex[:12]}"


class Provider(ABC):
    """One cloud. Every call goes to the provider's API; results are plain data from ``models``.

    Methods raise ProviderError, NotFound for an unknown id, and CredentialError without a key.
    """

    name: ClassVar[str]

    def __init__(self, resolver: CredentialResolver, settings: dict[str, Any] | None = None) -> None:
        self._resolver = resolver
        self.settings = settings or {}

    # -- credentials -------------------------------------------------------
    def credential(self, scope: Scope) -> Secret:
        """The key for a call. Reads use READ, everything that changes something uses WRITE.
        Raises CredentialError if there is none."""
        return self._resolver.get(self.name, scope)

    # -- read --------------------------------------------------------------
    @abstractmethod
    def list_shapes(self, kind: Kind | None = None) -> list[Shape]:
        """What can be rented, including shapes that are sold out. ``kind`` None means both."""

    @abstractmethod
    def list_instances(self) -> list[Instance]:
        """All of the account's instances, also those podctl did not create."""

    @abstractmethod
    def get_instance(self, instance_id: str) -> Instance:
        """The current state of one instance. Raises NotFound for an unknown id."""

    @abstractmethod
    def balance(self) -> Balance:
        """Money left, and the hourly cost of what is running."""

    # -- write -------------------------------------------------------------
    @abstractmethod
    def create_instance(self, spec: InstanceSpec) -> Instance:
        """Rent an instance; billing starts here. It may not have booted yet.

        Must raise OutcomeUnknown if it may exist although the call failed: callers then look for it
        by name. The provider may fill in missing fields of ``spec``, such as its name.
        """

    @abstractmethod
    def destroy_instance(self, instance_id: str) -> None:
        """Delete an instance and its disk, which ends its billing. Volumes stay."""

    def stop_instance(self, instance_id: str) -> None:
        """Stop an instance without deleting it; storage may still be billed. What survives on its disk
        depends on the provider. Raises NotImplementedError where there is no such thing."""
        raise NotImplementedError(f"{self.name} does not support stop")

    def start_instance(self, instance_id: str) -> None:
        """Start a stopped instance again. Raises NotImplementedError where there is no such thing."""
        raise NotImplementedError(f"{self.name} does not support start")

    def set_auto_stop(self, instance_id: str, at: datetime | None) -> Instance:
        """Set (datetime) or clear (None) the provider-side auto-stop time."""
        raise NotImplementedError(f"{self.name} does not support auto-stop")

    # -- finding a pod whose create call went wrong -------------------------
    lookup_delay: ClassVar[float] = 2.0  # seconds between lookups by name

    def find_by_name(self, name: str) -> list[Instance]:
        """Instances with exactly this name, without terminated ones."""
        return [i for i in self.list_instances() if i.name == name and i.status is not Status.TERMINATED]

    def recover_create(self, name: str, since: datetime, *, tries: int = 3) -> Instance | None:
        """The pod a failed create call made after all: exactly one pod called ``name``
        that isn't older than the call (two minutes of clock skew allowed)."""
        for attempt in range(tries):
            if attempt:
                time.sleep(self.lookup_delay)
            try:
                hits = self.find_by_name(name)
            except ProviderError:
                continue
            hits = [i for i in hits if i.created_at is None or i.created_at >= since - timedelta(minutes=2)]
            if hits:
                return hits[0] if len(hits) == 1 else None
        return None

    # -- helpers (generic, override if the provider has something better) --
    def find_shape(self, shape_id: str) -> Shape | None:
        """One shape by id; None if the provider does not list it. Override it if ids can carry a count."""
        return next((s for s in self.list_shapes() if s.id == shape_id), None)

    def wait_until_usable(self, instance_id: str, *, require_ssh: bool = True, ssh_grace: float = 90,
                          timeout: float = 600, on_poll: Callable[[Instance], None] | None = None) -> Instance:
        """RUNNING and (if wanted) an SSH endpoint published. If it's RUNNING but no
        endpoint shows up within ``ssh_grace`` seconds, give up waiting for ssh
        (or raise if ``require_ssh``)."""
        running_since: list[float] = []

        def ready(i: Instance) -> bool:
            if i.status is not Status.RUNNING:
                return False
            if i.ssh is not None:
                return True
            if not running_since:
                running_since.append(time.monotonic())
            if time.monotonic() - running_since[0] > ssh_grace:
                if require_ssh:
                    raise ProviderError(f"{instance_id} is RUNNING but has no public SSH endpoint after "
                                        f"{ssh_grace:.0f}s (shape/region without public IP?)")
                return True
            return False

        return self.wait_for(instance_id, ready, timeout=timeout, on_poll=on_poll)

    def wait_for(
        self,
        instance_id: str,
        predicate: Callable[[Instance], bool] = lambda i: i.status is Status.RUNNING,
        timeout: float = 600,
        interval: float = 5,
        on_poll: Callable[[Instance], None] | None = None,
    ) -> Instance:
        """Poll every ``interval`` seconds until ``predicate`` holds. ``on_poll`` sees every state.
        Raises ProviderError if the instance is terminated meanwhile, and TimeoutError after ``timeout``."""
        deadline = time.monotonic() + timeout
        while True:
            inst = self.get_instance(instance_id)
            if on_poll:
                on_poll(inst)
            if predicate(inst):
                return inst
            if inst.status is Status.TERMINATED:
                raise ProviderError(f"{instance_id} terminated while waiting")
            if time.monotonic() > deadline:
                raise TimeoutError(f"{instance_id} not ready after {timeout:.0f}s (status={inst.raw_status})")
            time.sleep(interval)
