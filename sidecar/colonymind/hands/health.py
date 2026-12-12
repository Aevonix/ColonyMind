"""Engine admission uses all callers' metrics, with bounded stale readings."""

import asyncio
from dataclasses import dataclass
from math import isfinite

import httpx

from colonymind.util.temporal import now_utc

from .metrics import parse_metrics
from .service_rate import DecodeWindow


@dataclass(frozen=True, slots=True)
class Capacity:
    endpoint: str
    reason: str | None
    pressure: float = 0.0
    fresh: bool = True
    decode_tok_s: float | None = None
    prefill_left: int = 0


class EngineHealth:
    def __init__(self, config, clock=None):
        self.config = config
        self.clock = clock or now_utc
        self.readings = {}
        self.last_poll = None
        self._lock = asyncio.Lock()
        self._client = None
        self._windows = {}
        self._rates = {}

    def record(self, family, *, running, waiting, kv, decode=None, prefill_left=0):
        if (not all(isfinite(x) and x >= 0 for x in (running, waiting))
                or (kv is not None and (not isfinite(kv) or not 0 <= kv <= 1))):
            self.invalidate(family)
            return
        now = self.clock()
        self.readings[family] = ({"running": running, "waiting": waiting, "kv": kv,
                                  "prefill_left": prefill_left}, now)
        if decode is None:
            self._forget_rate(family)
        else:
            if family not in self._windows:
                self._windows[family] = DecodeWindow()
            self._rates[family] = self._windows[family].update(now, decode)

    def _forget_rate(self, family):
        self._windows.pop(family, None)
        self._rates.pop(family, None)

    def invalidate(self, family):
        self.readings.pop(family, None)
        self._forget_rate(family)

    async def close(self):
        async with self._lock:
            if self._client is not None:
                await self._client.aclose()
                self._client = None

    async def _read(self, family, url):
        try:
            async with asyncio.timeout(self.config["poll_seconds"]):
                response = await self._client.get(url)
            response.raise_for_status()
            parsed = parse_metrics(response.text, with_decode=True)
            if parsed is None:
                raise ValueError("incomplete metrics")
            self.record(family, **parsed)
        except (TimeoutError, httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError):
            self.invalidate(family)

    async def refresh(self):
        """Read configured endpoints at most once per poll interval.

        Endpoints are supplied by the host under health.metrics_urls. No socket
        is opened when none are configured. The request timeout is one poll
        interval, an assumption, and errors invalidate only the affected endpoint.
        """
        endpoints = self.config.get("metrics_urls", {})
        if not endpoints:
            return
        requested = self.clock()
        async with self._lock:
            # A slow endpoint may take the entire interval. Calls already
            # waiting for this poll should not start a second round on exit.
            if self.last_poll and 0 <= (requested - self.last_poll).total_seconds() < self.config["poll_seconds"]:
                return
            self.last_poll = requested
            # Reuse TLS and transport setup. Idle sockets count as live clients
            # on some engines and would prevent a clean maintenance window.
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=self.config["poll_seconds"],
                                                 limits=httpx.Limits(max_keepalive_connections=0))
            try:
                await asyncio.gather(*(self._read(family, url) for family, url in endpoints.items()))
            finally:
                self._client.cookies.clear()

    def endpoint(self, family, provider):
        """Provider-specific meters override a shared family meter."""
        return provider if provider in self.config.get("metrics_urls", {}) else family

    def capacity(self, family, provider, priority, occupied, assigned, held):
        """Evaluate one physical queue, keeping stale fallback bounded per family."""
        endpoint = self.endpoint(family, provider)
        reading = self.readings.get(endpoint)
        if not reading or not 0 <= (self.clock() - reading[1]).total_seconds() <= self.config["poll_seconds"]:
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
        pressure = max(assigned, load + metrics["waiting"]) / limit
        return Capacity(endpoint, None, pressure=pressure, decode_tok_s=self._rates.get(endpoint),
                        prefill_left=metrics["prefill_left"])

    def admit(self, family, priority, occupied):
        """Compatibility API for callers with only a shared family meter."""
        return self.capacity(family, None, priority, occupied, occupied, 0).reason
