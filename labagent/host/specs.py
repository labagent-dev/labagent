"""NVIDIA's own peak figures, to compare a measurement with. Only numbers read on NVIDIA's pages or datasheets (2026-12-29 and 30): a card or a value that
could not be confirmed there is left out, not guessed. bf16 is without sparsity (NVIDIA mostly prints twice that)."""
from __future__ import annotations

from typing import Any, Dict

KEYS = ("tflops_32bit", "tflops_bf16", "memory_gb_s")
_SITE = "https://www.nvidia.com/en-us/"
# The name nvidia-smi gives: (32-bit TFLOPS, bf16 TFLOPS, memory GB/s, page)
CARDS = {
    "NVIDIA L4": (30.3, 121, 300, "data-center/l4/"),
    "NVIDIA L40S": (91.6, 362.05, 864, "data-center/l40s/"),
    "NVIDIA A10": (31.2, 125, 600, "data-center/products/a10-gpu/"),
    "NVIDIA A30": (10.3, 165, 933, "data-center/products/a30-gpu/"),
    "NVIDIA A100 80GB PCIe": (19.5, 312, 1935, "data-center/a100/"),
    "NVIDIA A100-SXM4-80GB": (19.5, 312, 2039, "data-center/a100/"),
    "NVIDIA H100 80GB HBM3": (67, 989.5, 3350, "data-center/h100/"),
    "NVIDIA H100 NVL": (60, 835.5, 3900, "data-center/h100/"),
    "NVIDIA H200": (67, 989.5, 4800, "data-center/h200/"),
    "NVIDIA H200 NVL": (60, 835.5, 4800, "data-center/h200/"),
    "NVIDIA B200": (None, None, 8000, "data-center/dgx-b200/"),     # 64 TB/s for the eight of a DGX B200. The page gives no 32-bit or bf16 figure
    "NVIDIA RTX A6000": (38.7, None, 768, "design-visualization/rtx-a6000/"),
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": (120, None, 1597, "data-center/rtx-pro-6000-blackwell-server-edition/"),
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": (125, None, 1792, "products/workstations/professional-desktop-gpus/rtx-pro-6000/"),
}


def compare(name: str, measured: Dict[str, Any]) -> Dict[str, Any]:
    """{"page": ..., "tflops_32bit": {"spec": 30.3, "pct": 38}, ...}, or {} for a card without confirmed figures."""
    card = CARDS.get(name)
    if not card:
        return {}
    found = {k: {"spec": s, "pct": round(measured[k] / s * 100)} for k, s in zip(KEYS, card) if s and measured.get(k)}
    return {"page": _SITE + card[3], **found} if found else {}
