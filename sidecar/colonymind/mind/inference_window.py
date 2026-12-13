"""An optional spare-capacity check for speculative model calls only."""
from __future__ import annotations

import asyncio
import os

import httpx

from colonymind.hands.metrics import parse_metrics


async def available() -> bool:
    """Defer on activity or missing metrics, before reserving an experiment slot.

    Only the host chooses the planner endpoint. No monitoring loop or persistent
    connection. Misses simply defer until the next otherwise eligible tick.
    """
    endpoint = os.getenv("COLONYMIND_TRIAL_METRICS_URL", "").strip()
    if not endpoint:
        return True
    try:
        async with asyncio.timeout(0.75):
            async with httpx.AsyncClient(trust_env=False, timeout=0.6) as client:
                response = await client.get(endpoint)
                response.raise_for_status()
                metrics = parse_metrics(response.text)
    except (TimeoutError, httpx.HTTPError, httpx.InvalidURL, ValueError):
        return False
    return bool(metrics and metrics["running"] == metrics["waiting"] == 0
                and (metrics["kv"] is None or metrics["kv"] < 0.9))
