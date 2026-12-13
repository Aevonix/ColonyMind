"""Validate every provider in a hand's route before it can be reserved."""

from math import isfinite

from pydantic import TypeAdapter, ValidationError

from .types import RouteContract


_CONTRACT = TypeAdapter(RouteContract)


def validate_contract(value):
    contract = _CONTRACT.validate_python(value)
    if (not contract.version or not contract.family or "text" not in contract.modalities
            or contract.context_tokens <= 0 or contract.max_output_tokens <= 0
            or contract.max_output_tokens > contract.context_tokens
            or not isfinite(contract.decode_tok_s) or contract.decode_tok_s <= 0
            or not 0 <= contract.tool_calls.success_share <= 1
            or contract.admission.family != contract.family):
        raise ValueError("invalid route contract")
    return contract


def needs_tools(kind, needs):
    return kind not in {"deep", "plan", "synthesize"} or bool(set(needs) & {"code", "shell", "web"})


def validate_chain(chain, configured, *, needs, kind, input_tokens, growth_tokens=0,
                   excluded_families=(), effort=2, audio_tool=None):
    """Return eligible providers and a reason for each dropped provider.

    Assumption: all kinds except deep, plan and synthesize require qualified
    tool calls. An explicit code, shell or web need always requires tools.
    The caller supplies context growth; no unmeasured provider limit is inferred.
    """
    valid, dropped = [], {}
    for provider in dict.fromkeys(chain):
        try:
            contract = validate_contract(configured[provider])
            required = {"text"}
            if "vision" in needs:
                required.add("image")
            use_tool = "audio" in needs and "audio" not in contract.modalities and bool(audio_tool)
            if "audio" in needs and not use_tool:
                required.add("audio")
            tools = use_tool or needs_tools(kind, needs)
            if not required.issubset(contract.modalities):
                reason = "modality"
            elif tools and not contract.tool_calls.qualified:
                reason = "tools"
            elif input_tokens + growth_tokens + contract.max_output_tokens > contract.context_tokens:
                reason = "context"
            elif contract.family in excluded_families:
                reason = "producer_family"
            elif effort not in contract.effort:
                reason = "effort"
            else:
                valid.append(provider)
                continue
        except (KeyError, TypeError, ValueError, ValidationError):
            reason = "contract"
        dropped[provider] = reason
    return valid, dropped


def plan_routes(config, role, kind, effort, needs, brief, excluded):
    """Freeze qualified route identities. A reservation may choose only from this set."""
    configured = config["contracts"]
    chain = config.get("routes", {}).get(role, [role] if role in configured else [])
    audio = config.get("modality_tools", {}).get("audio", {})
    tool = audio.get("tool") if kind in audio.get("kinds", []) else None
    inputs = len(brief.encode())
    growth = config.get("context_growth_tokens", {}).get(kind, 0)
    valid, dropped = validate_chain([chain] if isinstance(chain, str) else chain, configured,
        needs=needs, kind=kind, input_tokens=inputs, growth_tokens=growth,
        excluded_families=excluded, effort=effort, audio_tool=tool)
    candidates = {}
    for provider in valid:
        contract = configured[provider]
        audio_tool = tool if "audio" in needs and "audio" not in contract["modalities"] else None
        candidates[provider] = {"family": contract["family"], "version": contract["version"],
                                "audio_tool": audio_tool}
    routing = {"effort": effort, "needs": needs, "requires_tools": needs_tools(kind, needs),
               "input_tokens": inputs, "growth_tokens": growth,
               "excluded_families": sorted(excluded), "candidates": candidates}
    return valid, dropped, routing
