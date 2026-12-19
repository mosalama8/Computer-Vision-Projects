"""Counts, subtotals, grand total and export helpers."""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List

from .config import Config
from .models import CoinResult


def build_summary(coins: List[CoinResult], cfg: Config) -> Dict[str, Any]:
    dens = {d.id: d for d in cfg.denominations}
    rows: Dict[str, Dict[str, Any]] = {
        d.id: {"id": d.id, "label": d.label, "value": d.value,
               "count": 0, "ambiguous": 0, "subtotal": Decimal("0")}
        for d in cfg.denominations
    }
    unclassified = uncalibrated = ambiguous = 0

    for c in coins:
        if c.status == "uncalibrated":
            uncalibrated += 1
        elif c.denomination_id is None:
            unclassified += 1
        else:
            if c.status == "ambiguous":
                ambiguous += 1
                if not cfg.classify.count_ambiguous:
                    continue
                rows[c.denomination_id]["ambiguous"] += 1
            r = rows[c.denomination_id]
            r["count"] += 1
            r["subtotal"] += Decimal(str(dens[c.denomination_id].value))

    per_den = []
    grand = Decimal("0")
    counted = 0
    for r in rows.values():
        grand += r["subtotal"]
        counted += r["count"]
        per_den.append({**r, "subtotal": float(r["subtotal"])})

    complete = unclassified == 0 and uncalibrated == 0 and ambiguous == 0
    return {
        "currency": cfg.currency.code,
        "per_denomination": per_den,
        "counted_coins": counted,
        "detected_coins": len(coins),
        "unclassified": unclassified,
        "uncalibrated": uncalibrated,
        "ambiguous": ambiguous,
        "grand_total": float(grand),
        "grand_total_text": cfg.money(float(grand)),
        "total_is_complete": complete,
    }


def coin_rows(coins: List[CoinResult]) -> List[Dict[str, Any]]:
    """Flat per-coin rows suitable for a table or CSV."""
    return [
        {
            "id": c.id,
            "label": c.label,
            "appearance": c.appearance,
            "status": c.status,
            "confidence": round(c.confidence, 3),
            "diameter_mm": None if c.diameter_mm is None else round(c.diameter_mm, 2),
            "diameter_px": round(c.diameter_px, 1),
            "x": round(c.x, 1),
            "y": round(c.y, 1),
            "value": c.value,
            "flags": ";".join(c.flags),
        }
        for c in coins
    ]
