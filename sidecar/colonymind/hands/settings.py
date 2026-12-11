"""Validation shared by file configuration and isolated hands controllers."""

from colonymind.removed_settings import reject_removed_settings

from .types import Kind


def _validate_routing(config):
    health = config.get("health", {})
    if not isinstance(health, dict):
        raise ValueError("hands.health must be a mapping")
    for field in ("metrics_urls", "running_limits", "family_caps"):
        values = health.get(field, {})
        if not isinstance(values, dict) or any(not isinstance(k, str) or not k.strip() for k in values):
            raise ValueError(f"hands.health.{field} must map nonempty names to values")
        for value in values.values():
            if field == "metrics_urls":
                if not isinstance(value, str) or not value.startswith(("http://", "https://")):
                    raise ValueError("hands.health.metrics_urls requires HTTP(S) URLs")
            elif type(value) is not int or value < 0:
                raise ValueError(f"hands.health.{field} requires nonnegative integer limits")

    tools = config.get("modality_tools", {})
    if not isinstance(tools, dict):
        raise ValueError("hands.modality_tools must be a mapping")
    if "audio" in tools:
        entry = tools["audio"]
        if (not isinstance(entry, dict) or not isinstance(entry.get("tool"), str)
                or not entry["tool"].strip() or not isinstance(entry.get("kinds"), list)
                or not all(isinstance(k, str) and k in {kind.value for kind in Kind} for k in entry["kinds"])):
            raise ValueError("hands.modality_tools.audio requires a tool name and a list of hand kinds")


def validate_limits(config):
    reject_removed_settings({"hands": config})
    if not isinstance(config, dict):
        raise ValueError("hands must be a mapping")
    _validate_routing(config)
    for group, fields in (
        ("cascade", ("max_per_task", "max_per_hour")),
        ("retention", ("events_days", "rows_days")),
        ("obligations", ("overdue_seconds",)),
        ("brief", ("max_tokens",)),
    ):
        values = config.get(group)
        if not isinstance(values, dict):
            raise ValueError(f"hands.{group} must be a mapping")
        for field in fields:
            value = values.get(field)
            if type(value) is not int or not 0 <= value <= 3_153_600_000:
                raise ValueError(f"hands.{group}.{field} must be a non-negative whole number "
                                 "no greater than 3153600000")
            if group == "brief" and value == 0:
                raise ValueError("hands.brief.max_tokens must be positive")
            if group == "retention" and value == 0:
                raise ValueError(f"hands.retention.{field} must be at least 1 day")
    return config
