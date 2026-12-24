"""The adapter follows Hermes module moves without masking an import failure."""
import pytest

from colonymind_shared import hermes_compat


@pytest.mark.parametrize("load,legacy,current", [
    (hermes_compat.send_module, "tools.send_message_tool", "gateway.outbound.send"),
    (hermes_compat.cron_args_module, "tools.cronjob_job_args", "cron.job_args"),
    (hermes_compat.spill_module, "tools.hook_output_spill", "agent.hook_output_spill"),
])
def test_resolve_only_a_moved_module(monkeypatch, load, legacy, current):
    calls = []

    def imported(name):
        calls.append(name)
        if name == legacy and missing:
            raise ModuleNotFoundError(name=missing)
        return name

    monkeypatch.setattr(hermes_compat, "import_module", imported)
    missing = None
    assert load() == legacy and calls == [legacy]
    calls.clear()
    missing = legacy
    assert load() == current and calls == [legacy, current]
    calls.clear()
    missing = "inner_dependency"
    with pytest.raises(ModuleNotFoundError) as error:
        load()
    assert error.value.name == missing and calls == [legacy]
