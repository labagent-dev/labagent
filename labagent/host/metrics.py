"""`labagent audit --metrics`: record the GPUs with Prometheus while a bench runs, and show them live in Grafana.

Three containers next to the test: NVIDIA's DCGM exporter, Prometheus and Grafana. All listen on the machine's own 127.0.0.1 only, so the way in
is an ssh tunnel. At the end the numbers are copied here and the containers are removed. Trouble with any of it never stops the bench.
"""
from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from html import escape
from itertools import groupby
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote as urlquote

IMAGES = {"exporter": "nvcr.io/nvidia/k8s/dcgm-exporter:4.8.0-4.10.0-distroless", "prometheus": "prom/prometheus:v3.17.0", "grafana": "grafana/grafana:13.4.1"}
PORTS = {"exporter": 19400, "prometheus": 19090, "grafana": 13000}       # not the usual ones: the machine may run its own
EVERY_S = 5
LOCAL_PORT = 3000
# Only plain device readings. The DCGM_FI_PROF_* ones need extra rights, and share the GPU's counters with the DCGM test itself.
# The names are given here, because the exporter's own defaults change between releases.
FIELDS = [("DCGM_FI_DEV_GPU_TEMP", "temperature_c", "GPU temperature", "C", "celsius"), ("DCGM_FI_DEV_MEMORY_TEMP", "memory_temperature_c", "Memory temperature", "C", "celsius"),
          ("DCGM_FI_DEV_POWER_USAGE", "power_w", "Power", "W", "watt"), ("DCGM_FI_DEV_SM_CLOCK", "clock_mhz", "GPU clock", "MHz", "rotmhz"),
          ("DCGM_FI_DEV_GPU_UTIL", "gpu_busy_pct", "GPU busy", "%", "percent"), ("DCGM_FI_DEV_FB_USED", "memory_used_mib", "GPU memory used", "MiB", "mbytes")]


def _dashboard() -> str:
    panels = [{"id": i + 1, "type": "timeseries", "title": title, "datasource": {"type": "prometheus", "uid": "labagent"},
               "gridPos": {"h": 9, "w": 12, "x": 12 * (i % 2), "y": 9 * (i // 2)},
               "fieldConfig": {"defaults": {"unit": unit if unit != "rotmhz" else "suffix: MHz", "custom": {"lineWidth": 2, "fillOpacity": 8, "showPoints": "never"}}, "overrides": []},
               "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
               "targets": [{"refId": "A", "expr": field, "legendFormat": "GPU {{gpu}}"}]}
              for i, (field, _, title, _, unit) in enumerate(FIELDS)]
    return json.dumps({"uid": "labagent-gpu", "title": "GPU during the test", "timezone": "browser", "refresh": f"{EVERY_S}s", "time": {"from": "now-30m", "to": "now"},
                       "schemaVersion": 39, "panels": panels}, indent=1)


def _files() -> Dict[str, str]:
    return {
        "counters.csv": "".join(f"{field}, gauge, {title} in {unit}\n" for field, _, title, unit, _ in FIELDS),
        "prometheus.yml": f"global:\n  scrape_interval: {EVERY_S}s\nscrape_configs:\n  - job_name: gpu\n    static_configs:\n      - targets: ['127.0.0.1:{PORTS['exporter']}']\n",
        "provisioning/datasources/labagent.yml": "apiVersion: 1\ndatasources:\n  - name: Prometheus\n    uid: labagent\n    type: prometheus\n    access: proxy\n"
                                                 f"    url: http://127.0.0.1:{PORTS['prometheus']}\n    isDefault: true\n",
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
    create = [f"{docker} create --name {_box('exporter')} {common} --gpus all -e NVIDIA_MIG_MONITOR_DEVICES= {IMAGES['exporter']} -f /labagent/counters.csv -a 127.0.0.1:{p['exporter']} -c {EVERY_S * 1000}",
              f"{docker} create --name {_box('prometheus')} {common} {IMAGES['prometheus']} --config.file=/labagent/prometheus.yml --storage.tsdb.path=/prometheus --web.listen-address=127.0.0.1:{p['prometheus']}",
              f"{docker} create --name {_box('grafana')} {common} {' '.join(f'-e {k}={v}' for k, v in env.items())} {IMAGES['grafana']}"]
    boxes = " ".join(_box(n) for n in IMAGES)
    return f"""set -e
umask 022
{stop_script(docker)}for i in {' '.join(IMAGES.values())}; do {docker} image inspect $i >/dev/null 2>&1 || {docker} pull -q $i </dev/null >&2; done
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
{files}""" + "".join(f"{c} >/dev/null\n" for c in create) + f"""for b in {boxes}; do {docker} cp "$t/c" $b:/labagent >&2; {docker} start $b >/dev/null; done
n=0
until {_ask(docker, 'query?query=' + FIELDS[0][0])} 2>/dev/null | grep -q '"value"'; do
  n=$((n+1)); if [ $n -ge 45 ]; then for b in {boxes}; do echo "== $b"; {docker} logs --tail 8 $b; done >&2; exit 1; fi; sleep 2
done
echo "now=$(date +%s)"
"""


def read_script(docker: str, begin: int) -> str:
    """Every reading since `begin`, in the machine's own time. Prometheus answers with at most 11,000 points per GPU."""
    ask = "".join(f"echo '@@ {name}'\n{_ask(docker, f'query_range?query={urlquote(field)}&start={begin}&end=$e&step=$s')} || true\necho\n" for field, name, *_ in FIELDS)
    return f"e=$(date +%s)\ns=$(( (e - {begin}) / 10000 + 1 )); if [ $s -lt {EVERY_S} ]; then s={EVERY_S}; fi\n{ask}"


Rows = Dict[Tuple[int, int], Dict[str, float]]


def read(text: str) -> Rows:
    """{(time, GPU): {reading: value}}"""
    rows: Rows = {}
    for name, body in re.findall(r"^@@ (\w+)\n(.*)$", text, re.M):
        try:
            found = json.loads(body)["data"]["result"]
        except (ValueError, KeyError, TypeError):
            continue
        for series in found:
            for t, v in series["values"]:
                if v != "NaN":
                    rows.setdefault((int(t), int(series["metric"]["gpu"])), {})[name] = float(v)
    return rows


def _during(t: int, steps: List[Tuple[str, int, int]]) -> str:
    return next((n for n, a, b in steps if a <= t < b), "")


def table(rows: Rows, begin: int, steps: List[Tuple[str, int, int]]) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["seconds", "time_utc", "step", "gpu"] + [f[1] for f in FIELDS])
    for (t, gpu), r in sorted(rows.items()):
        w.writerow([t - begin, f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%dT%H:%M:%SZ}", _during(t, steps), gpu] + [f"{r[f[1]]:g}" if f[1] in r else "" for f in FIELDS])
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
    shown = [f for f in FIELDS if f[1] in ("temperature_c", "power_w", "clock_mhz") and any(f[1] in r for r in rows.values())]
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
    for k, (_, key, label, unit, _) in enumerate(shown):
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
