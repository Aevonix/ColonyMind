"""Resolve explicit effort against a host-supplied role matrix."""


ROLES = {"coding": "coding", "deep": "deep", "research": "deep", "ops": "coding",
         "media": "media", "plan": "deep", "synthesize": "deep", "verify": "verify",
         "integrate": "coding"}


def route(kind, config, requested_effort=None):
    """Use the requested level, falling back to the default role for sparse matrices."""
    effort = 2 if requested_effort is None else int(requested_effort)
    if effort not in range(4):
        raise ValueError("invalid effort")
    cell = config.get("matrix", {}).get(kind, {})
    role = cell
    if isinstance(cell, dict):
        default = cell.get("2", cell.get(2, ROLES[kind]))
        role = cell.get(str(effort), cell.get(effort, default))
    if isinstance(role, dict):
        role = role.get("role")
    if not isinstance(role, str) or not role:
        raise ValueError("invalid role matrix")
    return role, effort
