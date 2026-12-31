"""What a rented machine took to start and what it cost: one small file per rental in ~/.labagent/rentals.

The instance list forgets a machine when it is deleted. This stays, so a benchmark can say how long the launch took and what the whole rental cost.
No address, key, account or cloud machine id is written here: the id is a hash, so a file can be published next to its result.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .engine import state_dir


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def folder() -> Path:
    return state_dir().parent / "rentals"


def rental_id(cloud: str, host_id: Any) -> str:
    return hashlib.sha256(f"{cloud}:{host_id}".encode()).hexdigest()[:12]


def between(a: Optional[str], b: Optional[str]) -> Optional[int]:
    try:
        return round((datetime.fromisoformat(str(b)) - datetime.fromisoformat(str(a))).total_seconds())
    except ValueError:
        return None


def of_state(state: Dict[str, Any], params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The public facts of a rental from the state of a `vm`. None when labagent did not create the machine in this state."""
    launch, cloud, hid = state.get("launch") or {}, state.get("cloud"), state.get("host_id")
    if not (hid and cloud and launch.get("requested_at")):
        return None
    cents = state.get("hourly_cents")
    out = {"id": rental_id(cloud, hid), "cloud": cloud, "vendor": params.get("vendor") or state.get("vendor") or cloud,
           "region": params.get("region") or state.get("region"), "instance_type": params.get("instance_type"), "os_image": params.get("os") or state.get("os") or state.get("os_image"),
           "gpu": state.get("gpu"), "gpu_count": state.get("gpu_count"), "disk_gb": state.get("disk_gb"), "spot": bool(state.get("spot")),
           "usd_hour": cents / 100 if isinstance(cents, (int, float)) else None, "disk_usd_hour": state.get("disk_usd_hour") or 0,
           **{k: launch.get(k) for k in ("requested_at", "accepted_at", "active_at", "ssh_at", "poll_seconds")},
           "launch_seconds": {"accepted": between(launch["requested_at"], launch.get("accepted_at")), "active": between(launch["requested_at"], launch.get("active_at")),
                              "ssh": between(launch["requested_at"], launch.get("ssh_at"))}}
    return out


def cost(rental: Dict[str, Any], seconds: Optional[int]) -> Optional[float]:
    """The hourly prices times the time. An estimate: each cloud rounds in its own way, and tax is not in it."""
    if seconds is None or rental.get("usd_hour") is None:
        return None
    return round((rental["usd_hour"] + (rental.get("disk_usd_hour") or 0)) * seconds / 3600, 4)


def save(rental: Optional[Dict[str, Any]], **more: Any) -> Optional[Dict[str, Any]]:
    """Write it, on top of what is there. Never raises: a full disk must not stop a delete."""
    if not rental:
        return None
    path = folder() / f"{rental['id']}.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        doc = {**old, **{k: v for k, v in rental.items() if v is not None}, **more, "schema": "labagent.rental/1"}
        if doc.get("deleted_at"):
            doc["rented_seconds"] = between(doc["requested_at"], doc["deleted_at"])
            doc["estimated_usd"] = cost(doc, doc["rented_seconds"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
        return doc
    except (OSError, ValueError):
        return None


def load_all() -> List[Dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder().glob("*.json"))] if folder().is_dir() else []
