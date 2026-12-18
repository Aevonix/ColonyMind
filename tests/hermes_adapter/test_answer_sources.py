"""Only a host callback can attach evidence to a direct assistant response."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from colonymind_hermes.capture import Capture, SessionMap, TurnOutbox, Undeliverable, deliver
from colonymind_hermes.client import Settings


@pytest.fixture
def capture(tmp_path):
    settings = Settings("offline", tmp_path / "unused", "", tmp_path, tmp_path, tmp_path / "outbox.db")
    sessions = SessionMap(settings, SimpleNamespace())
    return Capture(sessions, TurnOutbox(settings.outbox_path), settings)


def begin(capture, session="room", turn="one", **kw):
    call = {"session_id": session, "turn_id": turn, "sender_id": "actor", "platform": "chat",
            "user_message": "Which train?", **kw}
    capture.pre_llm_call(**call)
    return call


def pin(capture, turn, refs):
    return capture.record_answer_sources(session_id=turn["session_id"], turn_id=turn["turn_id"], source_refs=refs)


def finish(capture, turn, response="Take the morning train.", **kwargs):
    capture.post_llm_call(**turn, assistant_response=response, **kwargs)
    return next(row["payload"] for row in capture.outbox.rows() if row["turn_id"] == turn["turn_id"])


def revision(label):
    return {"source_id": label, "source_version": "a" * 64}


def test_untrusted_fields_and_stale_turns(capture):
    call = begin(capture)
    ref = [revision("evidence")]
    assert pin(capture, {**call, "session_id": "other"}, ref) is False
    assert pin(capture, {**call, "turn_id": "other"}, ref) is False
    newer = begin(capture, turn="two")
    assert pin(capture, call, ref) is False
    raw = finish(capture, newer, source_refs=ref, assistant_source_refs=ref,
                 source_dependencies={"source_refs": ref}, assistant_input_refs=ref)
    assert "assistant_source_refs" not in raw and "assistant_input_refs" not in raw
    assert pin(capture, newer, ref) is False


def test_only_direct_live_turn(capture):
    ref = [revision("source")]
    turn = begin(capture, parent_session_id="other")
    assert pin(capture, turn, ref) is False
    interrupted = begin(capture, turn="two")
    assert pin(capture, interrupted, ref) is True
    capture.on_native_turn_settled(session_id="room", turn_id="two")
    assert pin(capture, interrupted, ref) is False
    blank = begin(capture, turn="three")
    assert pin(capture, blank, ref) is True
    assert "assistant_source_refs" not in finish(capture, blank, response="")


def test_results_pin_atomically_and_survive_reopen(capture):
    call = begin(capture)
    original = revision("a")
    assert pin(capture, call, [original, original]) is True
    original.update(source_id="different")
    for bad in [None, [], [None], [revision("one")], [revision("")], [revision("x" * 257)],
                [dict(original, extra=0)], [dict(original, source_version="f" * 63)],
                [revision("never-added"), dict(revision("a"), source_version="b" * 64)]]:
        assert pin(capture, call, bad) is False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(lambda i: pin(capture, call, [revision(i)]), "dcbab"))
    saved = finish(capture, call)
    assert saved["assistant_source_refs"] == [revision(i) for i in "abcd"]
    assert "assistant_input_refs" not in saved
    assert finish(capture, call, response="Duplicate") == saved
    reopened = TurnOutbox(capture.settings.outbox_path)
    assert reopened.rows()[0]["payload"] == saved


def test_no_downgrade_or_payload_substitution(capture):
    call = begin(capture, turn="one/part")
    ref = [revision("evidence")]
    assert pin(capture, call, ref)
    saved = finish(capture, call)
    client = Mock()
    client.resolve_contact.return_value = {"contact_id": "participant"}
    client.put.return_value = SimpleNamespace(status_code=404)
    with pytest.raises(Undeliverable):
        deliver(client, capture.sessions, capture.settings, saved)
    client.post.assert_not_called()
    assert client.put.call_args.args[0] == "/v2/host/turns/source-linked/one%2Fpart"
    body = client.put.call_args.kwargs["json"]
    assert body["assistant_source_refs"] == ref and "assistant_input_refs" not in body
    assert body["user_message"]["content"] == call["user_message"]
    plain = finish(capture, begin(capture, turn="next"))
    assert "assistant_source_refs" not in plain


def test_no_silent_eviction(capture):
    first = begin(capture)
    assert pin(capture, first, [revision("kept")]) is True
    for i in range(255):
        begin(capture, session=f"user-{i}", turn=f"request-{i}")
    overflow = begin(capture, session="overflow", turn="overflow")
    assert pin(capture, overflow, [revision("missing")]) is False
    assert finish(capture, first)["assistant_source_refs"] == [revision("kept")]
