#!/usr/bin/env bash
# labagent audit: runs ON the GPU machine, over ssh, from stdin. READ ONLY: it installs nothing, writes no file, starts no container
# and changes no setting. It only prints facts. What they mean is decided in check.py.
#
# Output: one "@@ name" line per section, the text, then "@@rc N". The last line is "@@ done": without it the run was cut short.
# SPEED=1 also downloads up to 8 seconds of a public file to /dev/null. HOST_ROOT is for tests: a folder to read /sys, /proc and /etc from.
export LC_ALL=C
R="${HOST_ROOT:-}"

# Every command gets a time limit (nvidia-smi can hang on a sick GPU) and an empty stdin (this script itself arrives on stdin).
lim() { local n=$1; shift; if command -v timeout >/dev/null 2>&1; then timeout -k 5 "$n" "$@" </dev/null; else "$@" </dev/null; fi; }
section() { local name=$1 rc; shift; echo "@@ $name"; "$@" 2>&1; rc=$?; printf '\n@@rc %s\n' "$rc"; }
has() { command -v "$1" >/dev/null 2>&1; }
# As root when that needs no password. Otherwise fail: the check then says "not checked", it never guesses.
root() { if [ "$(id -u)" = 0 ]; then lim 20 "$@"; elif has sudo; then lim 20 sudo -n "$@"; else return 126; fi; }

os() {
  sed -n -e 's/^ID=/id=/p' -e 's/^VERSION_ID=/version=/p' "$R/etc/os-release" | tr -d '"'
  echo "kernel=$(uname -r)"; echo "arch=$(uname -m)"
  echo "cpus=$(getconf _NPROCESSORS_ONLN)"
  awk '/^MemTotal:/ {print "mem_kb=" $2}' "$R/proc/meminfo"
  if [ -e "$R/.dockerenv" ] || [ -e "$R/run/.containerenv" ] || grep -qsE 'docker|kubepods|containerd' "$R/proc/1/cgroup"; then echo container=yes; else echo container=no; fi
  if [ -e "$R/var/run/reboot-required" ]; then echo reboot=yes; else echo reboot=no; fi
}

# NVIDIA devices on the PCI bus, from sysfs, so it works with no driver and no lspci: address, device id, class, driver in use.
pci() {
  local d drv
  for d in "$R"/sys/bus/pci/devices/*; do
    [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
    drv=$(readlink "$d/driver" 2>/dev/null); drv=${drv##*/}
    echo "${d##*/} $(cat "$d/device") $(cat "$d/class") ${drv:-none}"
  done
}

module() {
  if [ -d "$R/sys/module/nvidia" ]; then echo loaded=yes; else echo loaded=no; fi
  if [ -d "$R/sys/module/nouveau" ]; then echo nouveau=yes; else echo nouveau=no; fi
  if [ -r "$R/proc/driver/nvidia/version" ]; then echo "version=$(head -1 "$R/proc/driver/nvidia/version")"; fi
  if has modinfo; then echo "license=$(lim 10 modinfo -F license nvidia 2>/dev/null | head -1)"; fi
  if has mokutil; then echo "secureboot=$(lim 10 mokutil --sb-state 2>/dev/null | head -1)"; fi
  return 0
}

GPU_FIELDS=index,name,driver_version,memory.total,memory.used,ecc.mode.current,ecc.errors.uncorrected.volatile.total,mig.mode.current,pcie.link.width.current,pcie.link.width.max,power.limit,ecc.errors.corrected.volatile.total
smi() { has nvidia-smi || return 127; lim 60 nvidia-smi --query-gpu="$GPU_FIELDS" --format=csv,noheader,nounits; }
replays() { has nvidia-smi || return 127; lim 60 nvidia-smi -q | awk -F: '/Replays Since Reset/ {gsub(/ /, "", $2); print $2}'; }
fabric_state() { has nvidia-smi || return 127; lim 60 nvidia-smi -q | awk '/^    Fabric$/ {f=1; next} f && /^        (State|Status) / {print; next} f && !/^        / {f=0}'; }
nvlink() { has nvidia-smi || return 127; lim 60 nvidia-smi nvlink --status; }
fabric_service() {
  has systemctl || return 127
  echo "active=$(lim 10 systemctl is-active nvidia-fabricmanager 2>/dev/null | head -1)"
  if has nv-fabricmanager; then echo "version=$(lim 10 nv-fabricmanager --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | head -1)"; fi
}

xid() {
  local log
  log=$(root dmesg 2>/dev/null) || log=$(lim 20 dmesg 2>/dev/null) || return 126
  printf '%s\n' "$log" | grep -E 'NVRM: Xid' | tail -20
  return 0
}

docker_info() {
  has docker || return 127
  local f='{{.ServerVersion}} {{range $k, $v := .Runtimes}}{{$k}} {{end}}' out
  if out=$(lim 20 docker info --format "$f" 2>/dev/null) && [ -n "${out// /}" ]; then echo "access=user"
  elif out=$(root docker info --format "$f" 2>/dev/null) && [ -n "${out// /}" ]; then echo "access=root"
  else return 1; fi
  echo "info=$out"
}
toolkit() { has nvidia-ctk || return 127; lim 10 nvidia-ctk --version; }
disk() { lim 20 df -PTk -x tmpfs -x devtmpfs -x squashfs 2>/dev/null || lim 20 df -Pk; }
speed() {
  has curl || return 127
  lim 15 curl -sL -o /dev/null --connect-timeout 5 --max-time 8 -w '%{http_code} %{size_download} %{speed_download}\n' \
    https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors
}

main() {
  section os os
  section pci pci
  section module module
  section smi smi
  section replays replays
  section fabric_state fabric_state
  section fabric_service fabric_service
  section nvlink nvlink
  section xid xid
  section docker docker_info
  section toolkit toolkit
  section disk disk
  if [ "${SPEED:-}" = 1 ]; then section speed speed; fi
  echo "@@ done"
}
main
