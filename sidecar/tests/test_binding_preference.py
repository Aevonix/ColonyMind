"""A call-local preference can only reorder eligible bindings."""
from unittest.mock import AsyncMock

import pytest

from colonymind.router.router import LLMResponse, LLMRouter
from colonymind.router.tiers import ModelTier

PLANNING = {"function_role": "planning", "max_output_tokens": 40}
PREFERRED = {**PLANNING, "preferred_binding": "Review"}


def configured(**overrides):
    def binding(name, **options):
        return {"baseUrl": "http://127.0.0.1:8123/v1", "model": name, "supportsTools": True,
                "contextTokens": 4096, "latencyMs": 20, **options}

    router = LLMRouter(tiers={})
    router.configure({
        "provider": "vllm", "models": {},
        "modelPool": {"first": binding("first"), "second": binding("second", reasoningTokens=400),
                      "Review": binding("review", reasoningTokens=200, **overrides), "other": binding("other")},
        "functionRoles": {"planning": {"candidates": ["first", "second", "Review"], "maxLatencyMs": 50}},
    })
    return router


@pytest.mark.parametrize("name", [None, False, [], {}, 1, "", "review", "other", "missing"])
def test_unknown_invalid_or_off_role_name_is_ignored(name):
    router = configured()
    ctx = {**PLANNING, "preferred_binding": name, "allow_fallback": False}
    assert router.function_config(context=ctx).model_id == "openai/first"
    assert router.function_output_tokens(context=ctx) == 40


@pytest.mark.parametrize("options,extra", [
    ({"supportsTools": False}, {"tools": [{"type": "function"}]}),
    ({"contextTokens": 512}, {"required_context_tokens": 2048}),
    ({"contextTokens": 512}, {"estimated_input_tokens": 490}),
    ({"latencyMs": 100}, {}),
    ({"baseUrl": "http://unlisted.invalid/v1"}, {}),
])
def test_preference_cannot_enable_an_ineligible_binding(options, extra):
    router = configured(**options)
    ctx = {**PREFERRED, "allow_fallback": False, **extra}
    assert router.function_config(context=ctx).model_id == "openai/first"
    assert router.function_output_tokens(context=ctx) == 40


async def test_preference_keeps_fallback_order_and_limits(monkeypatch):
    router = configured()
    unchanged = router._snapshot.revision
    assert router.function_config(context=PREFERRED).model_id == "openai/review"
    assert router.function_output_tokens(context=PREFERRED) == 440
    assert router.function_output_tokens(context={**PREFERRED, "allow_fallback": False}) == 240
    reply = LLMResponse("fixture", ModelTier.MEDIUM, "openai/second", "answer", {"total_tokens": 12}, 1, 0)
    send = AsyncMock(side_effect=[TimeoutError(), TimeoutError(), reply])
    monkeypatch.setattr(router, "_litellm_call", send)
    response = await router.complete([{"role": "user", "content": "Fixture"}], context=PREFERRED)
    assert [(a.kwargs["config"].model_id, a.kwargs["max_output_tokens"]) for a in send.await_args_list] == [
        ("openai/review", 240), ("openai/first", 40), ("openai/second", 440)]
    assert response.binding == "second" and [a["binding"] for a in response.prior_attempts] == ["Review", "first"]
    assert router.function_config(context=PLANNING).model_id == "openai/first"
    assert router._snapshot.revision == unchanged


async def test_no_fallback_does_not_advance_past_a_failed_preference(monkeypatch):
    router = configured()
    send = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(router, "_litellm_call", send)
    with pytest.raises(RuntimeError, match="No eligible local model"):
        await router.complete([{"role": "user", "content": "Fixture"}], context={**PREFERRED, "allow_fallback": False})
    send.assert_awaited_once()
    assert send.await_args.kwargs["config"].model_id == "openai/review"


@pytest.mark.parametrize("tools", [None, [{"type": "function"}]])
async def test_dispatch_rechecks_the_actual_prompt_and_tools(monkeypatch, tools):
    router = configured(contextTokens=512, supportsTools=False)
    context = {**PREFERRED, "allow_fallback": False}
    assert router.function_config(context=context).model_id == "openai/review"
    msg = "Fixture" if tools else "Long neutral input. " * 240
    reply = LLMResponse("fixture", ModelTier.MEDIUM, "openai/first", "answer", {"total_tokens": 12}, 1, 0)
    send = AsyncMock(return_value=reply)
    monkeypatch.setattr(router, "_litellm_call", send)
    response = await router.complete([{"role": "user", "content": msg}], context=context, tools=tools)
    send.assert_awaited_once()
    assert send.await_args.kwargs["config"].model_id == "openai/first"
    assert response.binding == "first" and response.prior_attempts == []
