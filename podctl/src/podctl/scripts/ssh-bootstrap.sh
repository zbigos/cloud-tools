#!/usr/bin/env bash
# Start an SSH server in images that don't ship one (Debian/Ubuntu or Alpine).
# Key-only root login. Needs PUBLIC_KEY and PODCTL_WORKDIR in the environment.
# Returns once sshd is up; callers decide what keeps the container alive.
set -e
if ! command -v sshd >/dev/null 2>&1 && [ ! -x /usr/sbin/sshd ]; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null
  elif command -v apk >/dev/null 2>&1; then
    apk add --no-cache openssh >/dev/null
  else
    echo "podctl: no package manager to install sshd" >&2; exit 1
  fi
fi
mkdir -p /root/.ssh /run/sshd "$PODCTL_WORKDIR"
chmod 700 /root/.ssh
printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null
/usr/sbin/sshd -o PermitRootLogin=prohibit-password -o PasswordAuthentication=no
echo "podctl: sshd up"
