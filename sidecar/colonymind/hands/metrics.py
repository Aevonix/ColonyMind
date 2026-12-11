"""Normalize a single engine's Prometheus scrape. Keep pool and stream KV distinct."""

from collections import defaultdict
from math import isfinite
import re


_SAMPLE = re.compile(r"([^\s{]+)(?:\{.*\})?\s+([^\s]+)(?:\s+[^\s]+)?\s*$")
_VLLM = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv": ("vllm:kv_cache_usage_perc",),
}
# Both names in each pair can be present. They are mirrors, not separate workers.
_TENSORFOLD = {
    "running": ("tensorfold:requests_running", "tensorfold:num_requests_running"),
    "waiting": ("tensorfold:requests_waiting", "tensorfold:num_requests_waiting"),
}
_SGLANG = {
    "running": ("sglang_num_running_reqs",),
    "waiting": ("sglang_num_waiting_reqs",),
    "kv": ("sglang_token_usage",),
}
_SCHEMAS = {"vllm": _VLLM, "tensorfold": _TENSORFOLD, "sglang": _SGLANG}
_SOURCES = {name: source for source, schema in _SCHEMAS.items()
            for names in schema.values() for name in names}


def parse_metrics(text):
    """Return all-caller load or None for partial, mixed or invalid readings.

    TensorFold exports stream/window ratios under both kv_cache_usage_ratio
    and kv_cache_usage_perc. Neither reports shared allocator occupancy.
    """
    samples = defaultdict(list)
    for line in text.splitlines():
        match = _SAMPLE.fullmatch(line.strip())
        if not match or match[1] not in _SOURCES:
            continue
        try:
            value = float(match[2])
        except ValueError:
            return None
        if not isfinite(value) or value < 0:
            return None
        samples[match[1]].append(value)

    engines = {_SOURCES[name] for name in samples}
    if len(engines) != 1:
        return None
    schema = _SCHEMAS[engines.pop()]
    reading = {"kv": None}
    for key, names in schema.items():
        series = next((samples[name] for name in names if name in samples), None)
        if not series:
            return None
        value = max(series) if key == "kv" else sum(series)
        if not isfinite(value) or (key == "kv" and value > 1):
            return None
        reading[key] = value
    return reading
