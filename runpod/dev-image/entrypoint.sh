#!/usr/bin/env bash
set +x +v
set -euo pipefail
umask 077

mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh

# RunPod injects account SSH keys through PUBLIC_KEY for custom images.
# See: https://docs.runpod.io/pods/configuration/use-ssh#full-ssh-via-public-ip-with-key-authentication
if [[ -n "${PUBLIC_KEY:-}" ]]; then
  printf '%s\n' "$PUBLIC_KEY" > /root/.ssh/authorized_keys
fi

if [[ ! -s /root/.ssh/authorized_keys ]]; then
  echo 'No SSH public key configured; refusing to start sshd.' >&2
  exit 1
fi
chmod 600 /root/.ssh/authorized_keys
unset PUBLIC_KEY

ssh-keygen -A
exec /usr/sbin/sshd -D -e
