"""The shell scripts that run on pods, from ``scripts/``."""

from __future__ import annotations

from importlib import resources

REMOTE_WORKDIR = "/workspace/job"


def script(name: str) -> str:
    """A shell script shipped in ``podctl/scripts/``."""
    return resources.files("podctl").joinpath("scripts", name).read_text()


def ssh_bootstrap() -> str:
    """Shell that installs/starts sshd with $PUBLIC_KEY, then returns."""
    return script("ssh-bootstrap.sh")


def ssh_bootstrap_cmd() -> list[str]:
    """Start command for images without an SSH server: sshd, then keep the container alive."""
    return ["bash", "-c", ssh_bootstrap() + "\nexec sleep infinity\n"]
