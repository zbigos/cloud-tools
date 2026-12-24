"""podctl: one small API over several clouds' rentable compute.

    from podctl import connect
    rp = connect("runpod")
    print(rp.balance())
    for s in rp.list_shapes(Kind.CPU): ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "0.1.0"

from .models import Balance, Instance, InstanceSpec, Kind, Shape, SSHInfo, Status  # noqa: E402

if TYPE_CHECKING:
    from .config import Config
    from .providers import Provider


def connect(provider: str | None = None, config: Config | None = None) -> Provider:
    """Build a provider client from the config file + credential chain."""
    from .config import Config
    from .providers import get_provider_class

    cfg = config or Config.load()
    name = provider or cfg.default_provider
    cls = get_provider_class(name)
    return cls(cfg.resolver(), cfg.provider_settings(name))


__all__ = ["connect", "Balance", "Instance", "InstanceSpec", "Kind", "Shape", "SSHInfo", "Status", "__version__"]
