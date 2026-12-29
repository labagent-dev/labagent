#!/usr/bin/env bash
# The security step of labagent host bench: runs ON the GPU machine, over ssh, from stdin. READ ONLY: it installs nothing, writes no file and
# changes no setting. It looks at this machine only, never at the network around it, and prints names and settings, never a secret's content.
# Same output format as collect.sh. HOST_ROOT is for tests.
export LC_ALL=C
R="${HOST_ROOT:-}"
lim() { local n=$1; shift; if command -v timeout >/dev/null 2>&1; then timeout -k 5 "$n" "$@" </dev/null; else "$@" </dev/null; fi; }
section() { local name=$1 rc; shift; echo "@@ $name"; "$@" 2>&1; rc=$?; printf '\n@@rc %s\n' "$rc"; }
has() { command -v "$1" >/dev/null 2>&1; }
root() { if [ "$(id -u)" = 0 ]; then lim 30 "$@"; elif has sudo; then lim 30 sudo -n "$@"; else return 126; fi; }
package() { has dpkg-query && lim 10 dpkg-query -W -f "$1" "$2" 2>/dev/null; }

os() {
  sed -n -e 's/^ID=/id=/p' -e 's/^VERSION_ID=/version=/p' "$R/etc/os-release" | tr -d '"'
  echo "kernel=$(uname -r)"
  echo "kernel_source=$(package '${source:Package}' "linux-image-$(uname -r)")"
  if has canonical-livepatch; then echo livepatch=yes; fi
  if has systemd-detect-virt; then echo "virt=$(lim 10 systemd-detect-virt 2>/dev/null)"; fi
  return 0
}

versions() {
  has nvidia-smi && echo "driver=$(lim 60 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  has nvidia-ctk && echo "toolkit=$(lim 10 nvidia-ctk --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | head -1)"
  has dockerd && echo "docker=$(lim 10 dockerd --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | head -1)"
  has containerd && echo "containerd=$(lim 10 containerd --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+[^ ]*' | head -1)"
  has runc && echo "runc=$(lim 10 runc --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+[^ ]*' | head -1)"
  # The distribution's own packages carry fixes under an old version number, so their numbers cannot be compared.
  local p
  for p in docker.io containerd runc; do [ -n "$(package '${Version}' "$p")" ] && echo "distro_$p=yes"; done
  return 0
}

updates() {
  has apt-get || return 127
  local now then
  now=$(date +%s); then=$(stat -c %Y "$R/var/lib/apt/lists" 2>/dev/null) && echo "list_age_days=$(( (now - then) / 86400 ))"
  local out
  out=$(lim 60 apt-get -s -o Debug::NoLocking=1 dist-upgrade 2>/dev/null) || return 1
  printf '%s\n' "$out" | grep '^Inst ' | grep -iE '[a-z]-security' | awk '{print "inst=" $2}'
  return 0
}

reboot() {
  if [ -e "$R/var/run/reboot-required" ]; then echo flag=yes; else echo flag=no; fi
  local d
  for d in "$R"/lib/modules/*; do [ -d "$d/kernel" ] && echo "installed=${d##*/}"; done
  return 0
}

ports() { has ss || return 127; root ss -H -tulnp 2>/dev/null || lim 20 ss -H -tuln; }
firewall() {
  local seen=1
  if has ufw; then root ufw status 2>/dev/null | head -1 && seen=0; fi
  if has iptables; then root iptables -S INPUT 2>/dev/null | head -40 && seen=0; fi
  return $seen
}
sshd_config() { local s; s=$(command -v sshd || echo /usr/sbin/sshd); root "$s" -T; }

# Each person who can log in: name, number, state of the password (P set, L locked, NP none), home.
accounts() {
  local name uid home shell
  while IFS=: read -r name _ uid _ _ home shell; do
    case "$shell" in */nologin|*/false|*/sync|*/halt|*/shutdown) [ "$uid" = 0 ] || continue;; esac
    echo "$name $uid $(root passwd -S "$name" 2>/dev/null | awk '{print $2}') $home"
  done <"$R/etc/passwd"
}

homes() { while IFS=: read -r _ _ _ _ _ h _; do echo "$h"; done <"$R/etc/passwd" | awk '!seen[$0]++'; }
keys() {
  has ssh-keygen || return 127
  root true || return 126
  local h f
  for h in $(homes); do
    for f in .ssh/authorized_keys .ssh/authorized_keys2; do
      root test -s "$R$h/$f" && root ssh-keygen -lf "$R$h/$f" 2>/dev/null | awk -v h="$h" '{print h, $0}'
    done
  done
  return 0
}

# Only whether the file is there. Its content is never read, apart from looking for the word "auth" in Docker's settings.
leftovers() {
  root true || return 126
  local h f
  for h in $(homes); do
    for f in .aws/credentials .netrc .git-credentials .kube/config .cache/huggingface/token .config/gcloud/application_default_credentials.json \
             .azure/msal_token_cache.json .ssh/id_rsa .ssh/id_ecdsa .ssh/id_ed25519 .bash_history; do
      root test -s "$R$h/$f" && echo "$h/$f"
    done
    root grep -qs '"auth"' "$R$h/.docker/config.json" && echo "$h/.docker/config.json"
  done
  return 0
}

docker_socket() {
  [ -S "$R/var/run/docker.sock" ] || [ -e "$R/var/run/docker.sock" ] || return 127
  echo "mode=$(root stat -c %a "$R/var/run/docker.sock" 2>/dev/null)"
}
bmc() { local d; for d in "$R"/dev/ipmi*; do [ -e "$d" ] && echo "device=${d##*/}"; done; return 0; }

main() {
  section os os
  section versions versions
  section updates updates
  section reboot reboot
  section ports ports
  section firewall firewall
  section sshd sshd_config
  section accounts accounts
  section keys keys
  section leftovers leftovers
  section docker_socket docker_socket
  section bmc bmc
  echo "@@ done"
}
main
