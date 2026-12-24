"""Native modules across Hermes 0.x and 1.x.

Only a missing legacy module selects the newer layout. A broken dependency
inside either implementation must remain visible to the plugin loader.
"""
from importlib import import_module


_LEGACY = {
    "spawn": "tools.delegate_tool",
    "background": "tools.async_delegation",
    "batch": "tools.delegate_tool_dispatch",
    "config": "tools.delegate_tool_config",
    "registry": "tools.delegate_tool_registry",
    "results": "tools.delegate_tool_results",
    "child_run": "tools.delegate_tool_child_run",
    "notifications": "tools.process_registry_notifications",
    "mcp_schema": "tools.mcp_tool_schema",
}
_MOVED = {
    "notifications": "agent.completion_notices.rendering",
    "mcp_schema": "tools.mcp.schema",
}


def module(name):
    legacy = _LEGACY[name]
    try:
        return import_module(legacy)
    except ModuleNotFoundError as exc:
        if exc.name != legacy:
            raise
    return import_module(_MOVED.get(name, f"agent.subagents.{name}"))


def delegate_bindings(spawn):
    """Hermes 1.0 also binds the function by value in its registry handler."""
    if getattr(spawn, "__name__", None) == "agent.subagents.spawn":
        return spawn, import_module("tools.delegate_task_tool")
    return (spawn,)


def replace_delegate(spawn, handler):
    bindings = delegate_bindings(spawn)
    if any(mod.delegate_task is not spawn.delegate_task for mod in bindings):
        raise RuntimeError("native delegation bindings have different owners")
    for mod in bindings:
        mod.delegate_task = handler


def restore_delegate(runtime):
    for mod in delegate_bindings(runtime.native.delegate_module):
        if getattr(mod.delegate_task, "_hands_runtime", None) is runtime:
            mod.delegate_task = runtime.original_delegate
