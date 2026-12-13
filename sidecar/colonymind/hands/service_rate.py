"""Bounded decode observations for replicas with completed-request counters."""

from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class DecodeTotals:
    tokens: float
    requests: float
    seconds: float
    started: float | None = None

    def follows(self, previous):
        return (self.started == previous.started and self.tokens >= previous.tokens
                and self.requests >= previous.requests and self.seconds >= previous.seconds)


class DecodeWindow:
    """Weight each token equally across recent completions on one endpoint.

    Use summed per-request decode seconds. Wall time would conflate idle
    periods, batching and prompt fills with the speed of the decoder.
    """

    MAX_SECONDS = 300
    MIN_REQUESTS = 4
    MIN_TOKENS = 128

    def __init__(self):
        self.samples = deque(maxlen=128)

    def update(self, now, totals):
        if self.samples:
            last, previous = self.samples[-1]
            if now < last or not totals.follows(previous):
                self.samples.clear()
        self.samples.append((now, totals))
        while (now - self.samples[0][0]).total_seconds() > self.MAX_SECONDS:
            self.samples.popleft()
        first = self.samples[0][1]
        requests = totals.requests - first.requests
        # Decode duration excludes each request's first output token.
        tokens = totals.tokens - first.tokens - requests
        seconds = totals.seconds - first.seconds
        if requests < self.MIN_REQUESTS or tokens < self.MIN_TOKENS or seconds <= 0:
            return None
        rate = tokens / seconds
        return rate if isfinite(rate) and rate > 0 else None
