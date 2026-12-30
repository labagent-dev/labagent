"""`labagent audit --metrics`: record the GPUs with Prometheus while a bench runs, and show them live in Grafana.

Containers next to the test: NVIDIA's DCGM exporter, the Prometheus node exporter, Prometheus and Grafana, with the dashboards that NVIDIA, vLLM and
the node exporter's users publish. All listen on the machine's own 127.0.0.1 only, so the way in is an ssh tunnel. At the end the numbers are copied
here and the containers are removed. Trouble with any of it never stops the bench.
"""
from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from html import escape
from itertools import groupby
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from shlex import quote
from urllib.parse import quote as urlquote

IMAGES = {"exporter": "nvcr.io/nvidia/k8s/dcgm-exporter:4.8.0-4.10.0-distroless", "node": "prom/node-exporter:v1.13.1", "prometheus": "prom/prometheus:v3.17.0",
          "grafana": "grafana/grafana:13.4.1"}
PORTS = {"exporter": 19400, "node": 19110, "prometheus": 19090, "grafana": 13000, "vllm": 19800}       # not the usual ones: the machine may run its own
PUBLISH = f"-p 127.0.0.1:{PORTS['vllm']}:8000"                          # a vLLM server's container, so that Prometheus can read its /metrics
EVERY_S = 5
LOCAL_PORT = 3000
# Other people's dashboards, unchanged: (file, where, sha256). Each at a fixed commit, and only used when the file is the one that was looked at.
_VLLM = "https://raw.githubusercontent.com/vllm-project/vllm/770a0d5eab903ce8c34f7fd24334cb190dabae94/examples/observability"
DASHBOARDS = [
    ("nvidia-dcgm", "https://raw.githubusercontent.com/NVIDIA/dcgm-exporter/517dd340bea6a7af9688a0f39992b203aec21bfe/grafana/dcgm-exporter-dashboard.json", "cfbe3c49b570cdfda93c67ccb3bce03464f24d2804cfd4a64e8c158405cffa2a"),
    ("vllm", f"{_VLLM}/prometheus_grafana/grafana.json", "f9de0e5032ca918f3c21f3b0bb90bfdcef5ca4657f0a7977cd9f73679f9ced16"),
    ("vllm-performance", f"{_VLLM}/dashboards/grafana/performance_statistics.json", "507f481a47ed3606826aa373704dd84b28dfc311456398fed73dc992d649c637"),
    ("vllm-queries", f"{_VLLM}/dashboards/grafana/query_statistics.json", "459de6707d482b462fc3922b5964a743bd5b2cc1f45365661eb04d7b7fd1faaa"),
    ("node-exporter-full", "https://grafana.com/api/dashboards/1860/revisions/46/download", "e58ddc5dc535d4c901f94da9648bc3e3d5ae7b6f78e98e185bce8b289961cea3")]


class Field(NamedTuple):
    dcgm: str
    key: str                                                            # the column in metrics.csv
    title: str
    unit: str
    grafana: str
    times: float = 1                                                    # from DCGM's unit to the column's
    kind: str = "gauge"


# The names are given here, because the exporter's own defaults change between releases. A card that lacks a reading just has none.
FIELDS = [Field("DCGM_FI_DEV_GPU_TEMP_CELSIUS", "temperature_c", "GPU temperature", "C", "celsius"),
          Field("DCGM_FI_DEV_MEMORY_TEMP_CELSIUS", "memory_temperature_c", "Memory temperature", "C", "celsius"),
          Field("DCGM_FI_DEV_BOARD_POWER_WATTS", "power_w", "Power", "W", "watt"),
          Field("DCGM_FI_DEV_SM_CLOCK_HERTZ", "clock_mhz", "GPU clock", "MHz", "hertz", 1e-6),
          Field("DCGM_FI_DEV_GPU_UTIL_RATIO", "gpu_busy_pct", "GPU busy", "%", "percentunit", 100),
          Field("DCGM_FI_DEV_FB_USED_BYTES", "memory_used_mib", "GPU memory used", "MiB", "bytes", 1 / 2**20),
          Field("DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS", "power_limit_w", "Power limit", "W", "watt"),
          Field("DCGM_FI_DEV_MEMORY_CLOCK_HERTZ", "memory_clock_mhz", "Memory clock", "MHz", "hertz", 1e-6),
          Field("DCGM_FI_DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL", "slowed_by_power_s", "Slowed down by the power limit, seconds so far", "s", "s", 1, "counter"),
          Field("DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL", "slowed_by_heat_s", "Slowed down by heat, seconds so far", "s", "s", 1, "counter"),
          Field("DCGM_FI_DEV_ECC_SBE_VOL_TOTAL", "memory_errors_corrected", "Memory errors, corrected", "count", "short", 1, "counter"),
          Field("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", "memory_errors_uncorrected", "Memory errors, not corrected", "count", "short", 1, "counter"),
          Field("DCGM_FI_DEV_XID_ERROR", "xid", "Last NVIDIA driver error (XID)", "code", "none"),
          Field("DCGM_FI_DEV_PCIE_REPLAY_TOTAL", "pcie_replays", "PCIe transfers sent again", "count", "short", 1, "counter"),
          Field("DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL", "energy_j", "Energy used", "J", "joule", 1, "counter"),
          Field("DCGM_FI_DEV_NVLINK_THROUGHPUT_BYTES_PER_SECOND", "nvlink_gb_s", "NVLink traffic", "GB/s", "Bps", 1e-9),
          Field("DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO", "engine_active_pct", "Compute engine active", "%", "percentunit", 100),
          Field("DCGM_FI_PROF_TENSOR_UTIL_RATIO", "tensor_active_pct", "Tensor cores active", "%", "percentunit", 100),
          Field("DCGM_FI_PROF_DRAM_UTIL_RATIO", "memory_active_pct", "GPU memory moving data", "%", "percentunit", 100),
          Field("DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND", "pcie_to_gpu_gb_s", "PCIe, to the GPU", "GB/s", "Bps", 1e-9),
          Field("DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND", "pcie_from_gpu_gb_s", "PCIe, from the GPU", "GB/s", "Bps", 1e-9)]


def _dashboard() -> str:
    panels = [{"id": i + 1, "type": "timeseries", "title": f.title, "datasource": {"type": "prometheus", "uid": "Prometheus"},
               "gridPos": {"h": 8, "w": 8, "x": 8 * (i % 3), "y": 8 * (i // 3)},
               "fieldConfig": {"defaults": {"unit": f.grafana, "noValue": "None so far" if f.key == "xid" else "This GPU does not report it", **({} if f.grafana == "celsius" else {"min": 0}), **({"max": 1} if f.grafana == "percentunit" else {}), "custom": {"lineWidth": 2, "fillOpacity": 8, "showPoints": "never"}}, "overrides": []},
               "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
               "targets": [{"refId": "A", "expr": f.dcgm, "legendFormat": "GPU {{gpu}}"}]}
              for i, f in enumerate(FIELDS)]
    links = [{"type": "dashboards", "title": "Dashboards", "tags": [], "asDropdown": False, "keepTime": True, "includeVars": False, "targetBlank": False}]
    return json.dumps({"uid": "labagent-gpu", "title": "GPU during the test", "timezone": "browser", "refresh": f"{EVERY_S}s", "time": {"from": "now-30m", "to": "now"},
                       "schemaVersion": 39, "links": links, "panels": panels}, indent=1)


def _files() -> Dict[str, str]:
    count = lambda fields: "".join(f"{f.dcgm}, {f.kind}, {f.title.replace(',', '')}\n" for f in fields)      # noqa: E731
    jobs = "".join(f"  - job_name: {job}\n    static_configs:\n      - targets: ['127.0.0.1:{PORTS[port]}']\n" for job, port in (("gpu", "exporter"), ("node", "node"), ("vllm", "vllm")))
    return {
        "counters.csv": count(FIELDS), "device.csv": count(f for f in FIELDS if "_PROF_" not in f.dcgm),
        "prometheus.yml": f"global:\n  scrape_interval: {EVERY_S}s\nscrape_configs:\n{jobs}",
        # Grafana works out the time a rate covers from timeInterval. At 5 s, vLLM's rate(...[$__interval]) would hold one reading and show nothing.
        "provisioning/datasources/labagent.yml": "apiVersion: 1\ndatasources:\n  - name: Prometheus\n    uid: Prometheus\n    type: prometheus\n    access: proxy\n"
                                                 f"    url: http://127.0.0.1:{PORTS['prometheus']}\n    isDefault: true\n    jsonData:\n      timeInterval: {3 * EVERY_S}s\n",
        "provisioning/dashboards/labagent.yml": "apiVersion: 1\nproviders:\n  - name: labagent\n    type: file\n    options:\n      path: /labagent/dashboards\n",
        "dashboards/gpu.json": _dashboard() + "\n"}


def _box(name: str) -> str:
    return f"labagent-{name}"


def _ask(docker: str, path: str) -> str:
    return f"{docker} exec {_box('prometheus')} wget -qO- \"http://127.0.0.1:{PORTS['prometheus']}/api/v1/{path}\""


def stop_script(docker: str) -> str:
    return f"old=$({docker} ps -aq --filter label=labagent=metrics)\nif [ -n \"$old\" ]; then {docker} rm -f -v $old >/dev/null; fi\n"


def start_script(docker: str) -> str:
    """The settings go in with `docker cp`, because the exporter's image has no shell and a mounted folder would stay behind on the machine."""
    p, common = PORTS, "--label labagent=metrics --network host"
    files = "".join(f"mkdir -p \"$t/c/$(dirname {name})\"\ncat >\"$t/c/{name}\" <<'LABAGENT_FILE'\n{body}LABAGENT_FILE\n" for name, body in _files().items())
    env = {"GF_SERVER_HTTP_ADDR": "127.0.0.1", "GF_SERVER_HTTP_PORT": p["grafana"], "GF_AUTH_ANONYMOUS_ENABLED": "true", "GF_AUTH_ANONYMOUS_ORG_ROLE": "Viewer",
           "GF_AUTH_DISABLE_LOGIN_FORM": "true", "GF_AUTH_BASIC_ENABLED": "false", "GF_ANALYTICS_REPORTING_ENABLED": "false", "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
           "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false", "GF_PATHS_PROVISIONING": "/labagent/provisioning",
           "GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH": "/labagent/dashboards/gpu.json"}
    # The image asks to watch MIG devices, and NVIDIA's Container Toolkit 1.16 refuses that to a container without extra rights (seen on Scaleway, 2026-12-30)
    # The DCGM_FI_PROF_* readings need SYS_ADMIN. Without it the exporter gives nothing at all (seen on an L40, 2026-12-30).
    exporter = lambda rights, fields: (f"{docker} create --name {_box('exporter')} {common} --gpus all {rights}-e NVIDIA_MIG_MONITOR_DEVICES= {IMAGES['exporter']} "      # noqa: E731
                                       f"-f /labagent/{fields}.csv -a 127.0.0.1:{p['exporter']} -c {EVERY_S * 1000}")
    create = [exporter("--cap-add SYS_ADMIN ", "counters"),
              f"{docker} create --name {_box('node')} {common} --pid host -v /:/host:ro {IMAGES['node']} --path.rootfs=/host --web.listen-address=127.0.0.1:{p['node']}",
              f"{docker} create --name {_box('prometheus')} {common} {IMAGES['prometheus']} --config.file=/labagent/prometheus.yml --storage.tsdb.path=/prometheus --web.listen-address=127.0.0.1:{p['prometheus']}",
              f"{docker} create --name {_box('grafana')} {common} {' '.join(f'-e {k}={v}' for k, v in env.items())} {IMAGES['grafana']}"]
    boxes = " ".join(_box(n) for n in IMAGES)
    get = "".join(f"get {name} {quote(url)} {digest}\n" for name, url, digest in DASHBOARDS)
    return f"""set -e
umask 022
{stop_script(docker)}for i in {' '.join(IMAGES.values())}; do {docker} image inspect $i >/dev/null 2>&1 || {docker} pull -q $i </dev/null >&2; done
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
{files}get() {{
  f="$t/c/dashboards/$1.json"
  curl -fsSL -m 30 -o "$f" "$2" </dev/null 2>/dev/null && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$3" ] || {{ rm -f "$f"; missing="$missing $1"; }}
}}
missing=
{get}""" + "".join(f"{c} >/dev/null\n" for c in create) + f"""for b in {boxes}; do {docker} cp "$t/c" $b:/labagent >&2; {docker} start $b >/dev/null; done
n=0
until {_ask(docker, 'query?query=' + FIELDS[0].dcgm)} 2>/dev/null | grep -q '"value"'; do
  n=$((n+1)); if [ $n -ge 45 ]; then for b in {boxes}; do echo "== $b"; {docker} logs --tail 8 $b; done >&2; exit 1; fi; sleep 2
  if [ $n = 15 ]; then
    echo "device_only=1"; {docker} rm -f {_box('exporter')} >/dev/null
    {exporter("", "device")} >/dev/null; {docker} cp "$t/c" {_box('exporter')}:/labagent >&2; {docker} start {_box('exporter')} >/dev/null
  fi
done
echo "missing=$missing"
echo "now=$(date +%s)"
"""


def read_script(docker: str, begin: int) -> str:
    """Every reading since `begin`, in the machine's own time. Prometheus answers with at most 11,000 points per GPU."""
    ask = "".join(f"echo '@@ {f.key}'\n{_ask(docker, f'query_range?query={urlquote(f.dcgm)}&start={begin}&end=$e&step=$s')} || true\necho\n" for f in FIELDS)
    return f"e=$(date +%s)\ns=$(( (e - {begin}) / 10000 + 1 )); if [ $s -lt {EVERY_S} ]; then s={EVERY_S}; fi\n{ask}"


Rows = Dict[Tuple[int, int], Dict[str, float]]


def read(text: str) -> Rows:
    """{(time, GPU): {reading: value}}"""
    rows: Rows = {}
    times = {f.key: f.times for f in FIELDS}
    for name, body in re.findall(r"^@@ (\w+)\n(.*)$", text, re.M):
        try:
            found = json.loads(body)["data"]["result"]
        except (ValueError, KeyError, TypeError):
            continue
        for series in found:
            for t, v in series["values"]:
                if v != "NaN":
                    rows.setdefault((int(t), int(series["metric"]["gpu"])), {})[name] = float(v) * times.get(name, 1)
    return rows


def _during(t: int, steps: List[Tuple[str, int, int]]) -> str:
    return next((n for n, a, b in steps if a <= t < b), "")


def table(rows: Rows, begin: int, steps: List[Tuple[str, int, int]]) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["seconds", "time_utc", "step", "gpu"] + [f.key for f in FIELDS])
    for (t, gpu), r in sorted(rows.items()):
        w.writerow([t - begin, f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%dT%H:%M:%SZ}", _during(t, steps), gpu] + [f"{r[f.key]:.10g}" if f.key in r else "" for f in FIELDS])
    return out.getvalue()


def _nice(top: float) -> float:
    """A round number at or just above `top`, for the end of an axis."""
    unit = 10 ** (len(str(int(max(top, 1)))) - 1)
    return next(m * unit for m in (1, 1.5, 2, 3, 4, 5, 6, 8, 10) if m * unit >= top)


def chart(rows: Rows, begin: int, steps: List[Tuple[str, int, int]], title: str) -> Optional[str]:
    """Temperature, power and clock under each other on one time axis. With several GPUs: their average as the line, lowest to highest as the band."""
    times = sorted({t for t, _ in rows})
    if len(times) < 2:
        return None
    gpus, span = len({g for _, g in rows}), times[-1] - begin
    left, width, height, gap, top = 64, 860, 130, 46, 84
    x = lambda t: left + width * max(0, min(1, (t - begin) / span))      # noqa: E731
    ink, soft, grid, blue, font = "#191919", "#666666", "#e6e6e6", "#257de0", "font-family='system-ui, sans-serif'"
    shown = [f for f in FIELDS if f.key in ("temperature_c", "power_w", "clock_mhz") and any(f.key in r for r in rows.values())]
    moments = [(t, [r for _, r in some]) for t, some in groupby(sorted(rows.items(), key=lambda kv: kv[0]), key=lambda kv: kv[0][0])]
    bottom = top + len(shown) * (height + gap) - gap
    out = [f"<text x='{left}' y='26' font-size='17' font-weight='600' fill='{ink}'>{escape(title)}</text>"]
    if gpus > 1:
        out.append(f"<text x='{left}' y='46' font-size='12' fill='{soft}'>Line: average of {gpus} GPUs. Band: lowest to highest GPU</text>")
    for name, a, b in steps:
        if b <= times[0] or a >= times[-1]:
            continue
        out.append(f"<line x1='{x(a):.1f}' x2='{x(a):.1f}' y1='{top - 4}' y2='{bottom}' stroke='{soft}' stroke-dasharray='3 4'/>")
        if x(b) - x(a) > 8 * len(name):
            out.append(f"<text x='{x(a) + 5:.1f}' y='{top - 24}' font-size='12' fill='{soft}'>{escape(name)}</text>")
    for k, (_, key, label, unit, *_) in enumerate(shown):
        y0 = top + k * (height + gap)
        per = [(t, [r[key] for r in by if key in r]) for t, by in moments]
        per = [(t, v) for t, v in per if v]
        end = _nice(max(max(v) for _, v in per))
        y = lambda v: y0 + height * (1 - v / end)                        # noqa: E731, B023
        for part in (0, 0.5, 1):
            out.append(f"<line x1='{left}' x2='{left + width}' y1='{y(end * part):.1f}' y2='{y(end * part):.1f}' stroke='{grid}'/>"
                       f"<text x='{left - 8}' y='{y(end * part) + 4:.1f}' font-size='11' text-anchor='end' fill='{soft}'>{end * part:g}</text>")
        peak = max(max(v) for _, v in per)
        out.append(f"<text x='{left}' y='{y0 - 8}' font-size='12' font-weight='600' fill='{ink}'>{label} ({unit}), highest {peak:,.0f}</text>")
        if gpus > 1:
            edge = [f"{x(t):.1f},{y(max(v)):.1f}" for t, v in per] + [f"{x(t):.1f},{y(min(v)):.1f}" for t, v in reversed(per)]
            out.append(f"<polygon points='{' '.join(edge)}' fill='{blue}' fill-opacity='0.18'/>")
        out.append(f"<polyline points='{' '.join(f'{x(t):.1f},{y(sum(v) / len(v)):.1f}' for t, v in per)}' fill='none' stroke='{blue}' stroke-width='2' stroke-linejoin='round'/>")
    each = next((m for m in (0.5, 1, 2, 5, 10, 15, 30, 60, 120) if span / 60 / m <= 8), 240)
    for k in range(int(span / 60 / each) + 1):
        out.append(f"<text x='{x(begin + k * each * 60):.1f}' y='{bottom + 20}' font-size='11' text-anchor='middle' fill='{soft}'>{k * each:g}</text>")
    out.append(f"<text x='{left + width}' y='{bottom + 38}' font-size='11' text-anchor='end' fill='{soft}'>minutes since the start</text>")
    w, h = left + width + 30, bottom + 50
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {font} role='img' aria-label='{escape(title, quote=True)}'>\n<rect width='100%' height='100%' fill='#ffffff'/>\n" + "\n".join(out) + "\n</svg>\n"
