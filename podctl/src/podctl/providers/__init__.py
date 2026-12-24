"""Provider registry: in-tree via ``@register``, out-of-tree via entry points."""

from __future__ import annotations

from importlib.metadata import entry_points

from .base import NotFound, OutcomeUnknown, Provider, ProviderError

_REGISTRY: dict[str, type[Provider]] = {}


def register(cls: type[Provider]) -> type[Provider]:
    """Class decorator for the providers in this package. The key is the class's ``name``."""
    _REGISTRY[cls.name] = cls
    return cls


def _load_builtin() -> None:
    from . import fake, runpod  # noqa: F401  (import registers)


def _load_entry_points() -> None:
    for ep in entry_points(group="podctl.providers"):
        if ep.name not in _REGISTRY:
            try:
                _REGISTRY[ep.name] = ep.load()
            except Exception:  # a broken plugin must not break the CLI
                pass


def available() -> dict[str, type[Provider]]:
    """All providers by name. One from this package wins over an entry point of the same name;
    an entry point that fails to import is left out silently."""
    _load_builtin()
    _load_entry_points()
    return dict(_REGISTRY)


def get_provider_class(name: str) -> type[Provider]:
    """Raises KeyError, listing the known names, if there is no such provider."""
    provs = available()
    if name not in provs:
        raise KeyError(f"unknown provider {name!r}; available: {', '.join(sorted(provs))}")
    return provs[name]


__all__ = ["Provider", "ProviderError", "NotFound", "OutcomeUnknown", "register", "available", "get_provider_class"]
