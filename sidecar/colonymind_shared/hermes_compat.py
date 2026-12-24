"""Resolve lazily imported Hermes modules across the 1.x package moves."""
from importlib import import_module


def _module(legacy, current):
    try:
        return import_module(legacy)
    except ModuleNotFoundError as exc:
        # A missing dependency in an installed implementation must surface.
        if exc.name != legacy:
            raise
    return import_module(current)


def send_module():
    return _module("tools.send_message_tool", "gateway.outbound.send")


def cron_args_module():
    return _module("tools.cronjob_job_args", "cron.job_args")


def spill_module():
    return _module("tools.hook_output_spill", "agent.hook_output_spill")
