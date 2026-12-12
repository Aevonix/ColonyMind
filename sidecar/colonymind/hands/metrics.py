"""Normalize a single engine's Prometheus scrape. Keep pool and stream KV distinct."""

from collections import defaultdict
from math import isfinite
import re

from .service_rate import DecodeTotals


_SAMPLE = re.compile(r"([^\s{]+)(?P<labels>\{.*\})?\s+(?P<value>[^\s]+)(?:\s+[^\s]+)?\s*$")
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
_DECODE = {
    "tensorfold": ("tensorfold:generation_tokens_total", "tensorfold:request_decode_seconds_count",
                   "tensorfold:request_decode_seconds_sum", "tensorfold:process_start_time_seconds"),
    "vllm": ("vllm:generation_tokens_total", "vllm:request_decode_time_seconds_count",
             "vllm:request_decode_time_seconds_sum", "process_start_time_seconds"),
}
_FILL = "tensorfold:filling_prompt_tokens_left"
_COUNTERS = frozenset(name for names in _DECODE.values() for name in names) | {_FILL}
_PREFIXES = tuple(_SOURCES) + tuple(_COUNTERS)


def _decode_totals(engine, samples, labels):
    if engine not in _DECODE:
        return None
    tokens, requests, seconds, started = _DECODE[engine]
    # There is no reliable mapping of several model/worker counters to
    # the physical queue. Preserve admission but skip timing in that case.
    if any(len(samples.get(k, ())) != 1 for k in (tokens, requests, seconds)):
        return None
    if not labels[tokens] == labels[requests] == labels[seconds]:
        return None
    if started in samples and len(samples[started]) != 1:
        return None
    totals = DecodeTotals(samples[tokens][0], samples[requests][0], samples[seconds][0],
                          samples[started][0] if started in samples else None)
    if not totals.tokens.is_integer() or not totals.requests.is_integer():
        return None
    return totals


def parse_metrics(text, *, with_decode=False):
    """Return all-caller load or None for partial, mixed or invalid readings.

    TensorFold exports stream/window ratios under both kv_cache_usage_ratio
    and kv_cache_usage_perc. Neither reports shared allocator occupancy.
    """
    samples = defaultdict(list)
    prefixes = _PREFIXES if with_decode else tuple(_SOURCES)
    invalid_counters = set()
    labels = {}
    for raw in text.splitlines():
        line = raw.lstrip()
        if not line.startswith(prefixes):
            continue
        match = _SAMPLE.fullmatch(line)
        if not match:
            continue
        name = match[1]
        optional = with_decode and name in _COUNTERS
        if not optional and name not in _SOURCES:
            continue
        if optional:
            labels[name] = match["labels"]
        try:
            value = float(match["value"])
        except ValueError:
            value = float("nan")
        if not isfinite(value) or value < 0:
            if optional:
                invalid_counters.add(name)
                continue
            return None
        samples[name].append(value)

    engines = {_SOURCES[name] for name in samples if name in _SOURCES}
    if len(engines) != 1:
        return None
    engine = engines.pop()
    schema = _SCHEMAS[engine]
    reading = {"kv": None}
    for key, names in schema.items():
        series = next((samples[name] for name in names if name in samples), None)
        if not series:
            return None
        value = max(series) if key == "kv" else sum(series)
        if not isfinite(value) or (key == "kv" and value > 1):
            return None
        reading[key] = value
    if with_decode and not invalid_counters.intersection(_DECODE.get(engine, ())):
        reading["decode"] = _decode_totals(engine, samples, labels)
    # Optional instantaneous work estimate. Never sum ambiguous stream samples.
    if with_decode and engine == "tensorfold" and _FILL not in invalid_counters:
        left = samples.get(_FILL, ())
        if len(left) == 1 and left[0].is_integer() and reading["running"]:
            reading["prefill_left"] = int(left[0])
    return reading
