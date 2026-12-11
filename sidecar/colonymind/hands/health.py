"""Engine admission uses all callers' metrics, with bounded stale readings."""

import asyncio
from dataclasses import dataclass
from math import isfinite

import httpx

from colonymind.util.temporal import now_utc

from .metrics import parse_metrics


@dataclass(frozen=True, slots=True)
class Capacity:
    endpoint: str
    reason: str | None
    pressure: float = 0.0
    fresh: bool = True


class EngineHealth:
    def __init__(self, config, clock=None):
        self.config = config
        self.clock = clock or now_utc
        self.readings = {}
        self.last_poll = None
        self._lock = asyncio.Lock()

    def record(self, family, *, running, waiting, kv):
        if (not all(isfinite(x) and x >= 0 for x in (running, waiting))
                or (kv is not None and (not isfinite(kv) or not 0 <= kv <= 1))):
            self.invalidate(family)
            return
        self.readings[family] = ({"running": running, "waiting": waiting, "kv": kv}, self.clock())

    def invalidate(self, family):
        self.readings.pop(family, None)

    async def refresh(self):
        """Read configured endpoints at most once per poll interval.

        Endpoints are supplied by the host under health.metrics_urls. No socket
        is opened when none are configured. The request timeout is one poll
        interval, an assumption, and errors invalidate only the affected endpoint.
        """
        endpoints = self.config.get("metrics_urls", {})
        if not endpoints:
            return
        async with self._lock:
            if self.last_poll and (self.clock() - self.last_poll).total_seconds() < self.config["poll_seconds"]:
                return
            self.last_poll = self.clock()
            async with httpx.AsyncClient(timeout=self.config["poll_seconds"]) as client:
                async def read(family, url):
                    try:
                        response = await client.get(url)
                        response.raise_for_status()
                        parsed = parse_metrics(response.text)
                        if parsed is None:
                            raise ValueError("incomplete metrics")
                        self.record(family, **parsed)
                    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError):
                        self.invalidate(family)
                await asyncio.gather(*(read(family, url) for family, url in endpoints.items()))

    def endpoint(self, family, provider):
        """Provider-specific meters override a shared family meter."""
        return provider if provider in self.config.get("metrics_urls", {}) else family

    def capacity(self, family, provider, priority, occupied, assigned, held):
        """Evaluate one physical queue, keeping stale fallback bounded per family."""
        endpoint = self.endpoint(family, provider)
        reading = self.readings.get(endpoint)
        if not reading or (self.clock() - reading[1]).total_seconds() > self.config["poll_seconds"]:
            allowed = priority == "owner" and occupied < self.config["unreadable_owner_cap"]
            return Capacity(endpoint, None if allowed else "metrics_unreadable", fresh=False)
        metrics = reading[0]
        limits = self.config["running_limits"]
        limit = limits.get(endpoint, limits.get(family))
        # All-caller gauges cover confirmed hands. Add new leases to protect
        # against bursts before dispatch. A hand can spend most of its lifetime
        # outside the engine, so use assigned work only to balance peers.
        load = metrics["running"] + held
        if (metrics["waiting"] > self.config["max_waiting"]
                or (metrics["kv"] is not None and metrics["kv"] >= self.config["max_kv_fraction"])
                or not limit or load >= limit):
            return Capacity(endpoint, "engine_busy")
        return Capacity(endpoint, None, pressure=max(assigned, load) / limit)

    def admit(self, family, priority, occupied):
        """Compatibility API for callers with only a shared family meter."""
        return self.capacity(family, None, priority, occupied, occupied, 0).reason
