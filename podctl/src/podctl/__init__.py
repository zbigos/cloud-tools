"""podctl: one small API over several clouds' rentable compute.

    from podctl import connect
    rp = connect("runpod")
    print(rp.balance())
    for s in rp.list_shapes(Kind.CPU): ...
"""

__version__ = "0.1.0"

from .models import Balance, Instance, InstanceSpec, Kind, Shape, SSHInfo, Status  # noqa: E402


def connect(provider: str | None = None, config=None):
    """Build a provider client from the config file + credential chain."""
    from .config import Config
    from .providers import get_provider_class

    cfg = config or Config.load()
    name = provider or cfg.default_provider
    cls = get_provider_class(name)
    return cls(cfg.resolver(), cfg.provider_settings(name))


__all__ = ["connect", "Balance", "Instance", "InstanceSpec", "Kind", "Shape", "SSHInfo", "Status", "__version__"]
