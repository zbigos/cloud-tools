"""For tests that draw or read images."""

import pytest


def has_pil() -> bool:
    try:
        import PIL  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


needs_pil = pytest.mark.skipif(not has_pil(), reason="PIL+numpy needed")
