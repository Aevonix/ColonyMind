"""Provider startup must honor live profile state on every cache hit."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest
import yaml
from colonymind_memory import provider


def defaults(name):
    return {
        "plugins": {
            "colonymind": {
                "sidecar_url": "http://fixture.invalid",
                "key_file": "example.key",
                "recall_notice": {"destination": "origin", "details": True},
            }
        },
        "memory": {"config": {"contact_id": name, "timezone": "UTC"}},
    }


def write(home, data):
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(provider, "_PROFILE_DEFAULTS", None)


def test_reuse_without_sharing_settings_or_skipping_override_reads(tmp_path, monkeypatch):
    data = defaults("one")
    data["unrelated"] = {"key": "discard-this-data"}
    data["memory"]["config"]["url"] = "https://second.invalid"
    write(tmp_path, data)
    parse = Mock(wraps=yaml.safe_load)
    monkeypatch.setattr(yaml, "safe_load", parse)
    first = provider._profile_config(tmp_path)
    first["recall_notice"]["details"] = False
    first["contact_id"] = "not persisted"
    saved = tmp_path / "colonymind-memory.json"
    saved.write_text(json.dumps({"url": "http://other.invalid", "api_key": "ephemeral"}))
    second = provider._profile_config(tmp_path)
    assert second["contact_id"] == "one" and second["recall_notice"]["details"] is True
    assert second["url"] == "http://other.invalid"
    assert second["api_key"] == "ephemeral"
    saved.write_text("bad json")
    with pytest.raises(ValueError):
        provider._profile_config(tmp_path)
    saved.write_text("{}")
    third = provider._profile_config(tmp_path)
    assert "api_key" not in third and third["url"] == "https://second.invalid"
    assert parse.call_count == 1
    assert all(v not in repr(provider._PROFILE_DEFAULTS) for v in ("ephemeral", "discard-this-data"))


def test_same_size_same_timestamp_rewrite_missing_and_invalid(tmp_path):
    path = write(tmp_path, defaults("one"))
    stamp = path.stat()
    assert provider._profile_config(tmp_path)["contact_id"] == "one"
    write(tmp_path, defaults("two"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert path.stat().st_size == stamp.st_size
    assert provider._profile_config(tmp_path)["contact_id"] == "two"
    for invalid in ("[bad", "[]", "memory: {config: bad}"):
        path.write_text(invalid)
        with pytest.raises(ValueError, match="invalid ColonyMind memory configuration"):
            provider._profile_config(tmp_path)
    path.rename(tmp_path / "retired")
    assert provider._profile_config(tmp_path) == {}


def test_unreadable_profile_never_falls_back_to_a_hit(tmp_path, monkeypatch):
    write(tmp_path, defaults("one"))
    assert provider._profile_config(tmp_path)["contact_id"] == "one"
    monkeypatch.setattr(type(tmp_path), "read_text", Mock(side_effect=PermissionError))
    with pytest.raises(ValueError):
        provider._profile_config(tmp_path)


def test_rotated_key_environment_and_identity_are_read_again(tmp_path, monkeypatch):
    monkeypatch.setenv("COLONYMIND_HOME", str(tmp_path))
    for name in ("COLONYMIND_API_KEY", "COLONYMIND_PERSONA_NAME", "COLONYMIND_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(provider, "_active_hermes_home", lambda: tmp_path)
    doc = defaults("one")
    key = tmp_path / "key"
    key.write_text("mock-first")
    key.chmod(0o600)
    doc["plugins"]["colonymind"]["key_file"] = str(key)
    write(tmp_path, doc)
    identity = tmp_path / "identity.yaml"
    identity.write_text("agent: {name: ProfileA}")
    p = provider.ColonyMindMemoryProvider()
    assert p._api_key == "mock-first" and p._agent_name == "ProfileA"
    key.write_text("mock-second")
    identity.write_text("agent: {name: ProfileB}")
    q = provider.ColonyMindMemoryProvider()
    assert q._api_key == "mock-second" and q._agent_name == "ProfileB"
    monkeypatch.setenv("COLONYMIND_API_KEY", "mock-env")
    assert provider.ColonyMindMemoryProvider()._api_key == "mock-env"
    assert "mock-" not in repr(provider._PROFILE_DEFAULTS)


@pytest.mark.parametrize(
    "extra",
    [
        {"api_key": "synthetic"},
        {"unknown": "value"},
        {"url": "https://name:password@fixture.invalid"},
        {"url": "https://fixture.invalid/hidden"},
        {"url": "https://fixture.invalid?extra=test"},
        {"recall_notice": {"extra": "unused"}},
        {"contact_id": "x" * 2049},
        {"timezone": ["test"]},
    ],
)
def test_unfamiliar_or_credential_settings_are_not_cached(tmp_path, extra):
    data = defaults("one")
    data["memory"]["config"].update(extra)
    write(tmp_path, data)
    for _ in range(2):
        assert provider._profile_config(tmp_path).items() >= extra.items()
        assert provider._PROFILE_DEFAULTS is None


def test_cross_profile_late_publish_never_returns_foreign_settings(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    write(a, defaults("first"))
    write(b, defaults("second"))
    parse = yaml.safe_load
    entered, ready = Event(), Event()

    def slow(text):
        if "first" in text:
            entered.set()
            assert ready.wait(10)
        return parse(text)

    monkeypatch.setattr(yaml, "safe_load", slow)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(provider._profile_config, a)
        assert entered.wait(10)
        try:
            assert provider._profile_config(b)["contact_id"] == "second"
        finally:
            ready.set()
        assert old.result()["contact_id"] == "first"
    assert provider._profile_config(b)["contact_id"] == "second"
