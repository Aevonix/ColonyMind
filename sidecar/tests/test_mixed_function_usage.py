"""Different attempts can report different subsets of usage fields."""
from types import SimpleNamespace

import pytest

from colonymind.usage import add_function_usage, charged_tokens, function_usage
from test_pr_mind_a3 import in_process_router
from test_router_reasoning_allowance import ThinkingModel


@pytest.mark.parametrize("swap", [True, False])
def test_sum_per_report_without_double_counting_breakdowns(swap):
    detailed = {"prompt_tokens": 130, "completion_tokens": 20, "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 90}, "completion_tokens_details": {"reasoning_tokens": 10}}
    parts = {"prompt_tokens": 41, "completion_tokens": 9, "total_tokens": 0}
    before, after = (detailed, parts) if swap else (parts, detailed)
    answer = SimpleNamespace(usage=after, prior_usage=before)
    assert charged_tokens(answer) == 200
    assert function_usage(answer) == {"prompt_tokens": 171, "completion_tokens": 29, "total_tokens": 200}
    assert detailed["total_tokens"] == 150 and parts["total_tokens"] == 0


def test_no_inferred_split_or_billing_for_unknowns():
    counts = {}
    for item in (None, {}, {"total_tokens": True, "prompt_tokens": -1, "completion_tokens": 0}):
        add_function_usage(counts, item)
    assert counts == {}
    add_function_usage(counts, {"prompt_tokens": 44})
    assert counts == {"prompt_tokens": 44}
    add_function_usage(counts, {"total_tokens": 110})
    assert counts == {"prompt_tokens": 44, "total_tokens": 154}
    add_function_usage(counts, {"completion_tokens": 15})
    assert counts == {"prompt_tokens": 44, "completion_tokens": 15, "total_tokens": 169}
    # A positive reported total takes precedence over the visible components.
    add_function_usage(counts, {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 18})
    assert counts == {"prompt_tokens": 53, "completion_tokens": 21, "total_tokens": 187}


@pytest.mark.parametrize("succeed", [True, False])
async def test_answer_and_error_include_mixed_attempts(monkeypatch, succeed):
    model = ThinkingModel()

    def respond(path, body):
        status, response = model(path, body)
        if body["model"] == "strong-neutral":
            response["usage"].pop("total_tokens")
            response["choices"][0]["message"]["content"] = ""
        elif not succeed:
            response["choices"][0]["message"]["content"] = ""
        return status, response

    router, requests = in_process_router(monkeypatch, respond)
    kwargs = {"messages": [{"role": "user", "content": "Fixture"}], "context": {"function_role": "reasoning"}}
    if succeed:
        outcome = await router.complete(**kwargs)
    else:
        with pytest.raises(RuntimeError) as exc:
            await router.complete(**kwargs)
        outcome = exc.value
    assert len(requests) == len(model.reported) == 2
    assert charged_tokens(outcome) == sum(model.reported)


async def test_retry_approval_and_final_charge_count_each_report_once(monkeypatch):
    model = ThinkingModel()

    def respond(path, body):
        status, response = model(path, body)
        if len(model.reported) == 1:
            response["usage"].pop("total_tokens")
            response["choices"][0]["message"]["content"] = ""
        elif len(model.reported) == 2:
            response["choices"][0]["finish_reason"] = "length"
            response["choices"][0]["message"]["content"] = ""
        return status, response

    router, requests = in_process_router(monkeypatch, respond)
    approvals = []

    async def approve(cap, spent):
        approvals.append(spent["total_tokens"])
        return cap

    result = await router.complete([{"role": "user", "content": "Fixture"}],
                                   context={"function_role": "reasoning", "max_output_tokens": 80,
                                            "length_retry_budget": approve})
    assert len(requests) == 3
    assert approvals == [sum(model.reported[:2])]
    assert charged_tokens(result) == sum(model.reported)
