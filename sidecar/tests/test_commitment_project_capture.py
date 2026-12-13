"""Preserve an owner project on new commitments using only the current direct turn."""
from contextlib import closing
from datetime import timedelta

import pytest

from colonymind.commitments import project_capture
from colonymind.commitments.extract import record_items
from colonymind.mind import project_ideas
from test_commitment_capture_safety import OWNER, SAM, _Router, _iso, _item, _now, _open, _reply, _setup, _turn

REVIEW = "Review the invoice totals"
COMPARE = "Compare the delivery dates"


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("COLONYMIND_PROJECT_CAPTURE", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_OWNERSHIP", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_NAMES", "Orchid,Park House")
    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)


def _capture(store, text, *items, turn="t-1", person=OWNER, private=True, existing=None):
    return record_items(list(items), person_id=person, owner_id=OWNER, commitment_store=store, owner_text=text,
                        existing=_open(store, person) if existing is None else existing, rejections=[],
                        turn_id=turn, private_owner_turn=private, conversation_text="[project: background] " + REVIEW)


@pytest.mark.parametrize("text,key", [
    ("[project: Willow Tree] I'll review the invoice totals.", "willow tree"),
    ("Please review the invoice totals [project: Q3-7].", "q3-7"),
    ("For Orchid, remind me to review the invoice totals on Monday.", "orchid"),
    ("Review the Orchid invoice totals by Friday.", "orchid"),
    ("Park House: review invoice totals", "park house"),
    ("I'll review the invoice totals for Park House tomorrow.", "park house"),
    ("I’ll review the invoice totals in https://github.com/Group/Items.git/issues/5", "group/items"),
])
def test_explicit_matches_use_discovery_identity_without_extra_metadata(tmp_path, text, key):
    store, _, _ = _setup(tmp_path)
    item = _item(REVIEW, metadata={"kind": "reminder", "project_id": "model guess"})
    result = _capture(store, text, item)
    row, = _open(store, OWNER)
    assert result["created"] == [row["id"]] and row["description"] == REVIEW
    assert row["metadata"] == {"source_turn": "t-1", "kind": "reminder", "project_id": key}
    assert project_ideas.link(row) == project_ideas.link({"person_id": OWNER, "description": text})
    assert item["metadata"]["project_id"] == "model guess"


@pytest.mark.parametrize("text", [
    "The Orchid launch was nice. Review the invoice totals.",
    "Review the invoice totals while discussing Orchid",
    "Forwarded: [project: Orchid] Review the invoice totals",
    "She said to review the invoice totals for Orchid",
    "Review the invoice totals from ‘[project: Orchid]’",
    'Review the invoice totals for "Orchid"',
    "Review the invoice totals for Orchid?", "Review the invoice totals for Orchid and Park House.",
    "[project: Orchid] Review the invoice totals for Park House.",
    "[project: Orchid] Review the invoice totals in https://github.com/group/other",
    "[project: Orchid] Review the invoice totals. [project: X] Compare dates",
    "Do not review the invoice totals for Orchid",
    "Review the invoice totals for Orchid instead of something else",
    "Review the invoice totals and then check fixtures for Orchid",
    "Review the invoice totals for Orchid-subproject",
    "[project: unknown] Review the invoice totals", "Review the invoice totals",
    "[project: Orchid] Compare the delivery dates", "Review the invoice totals [project: x] and verify receipts",
    "[project: Orchid] Review the invoice totals\n> Compare the delivery dates",
    "[project: Orchid] Review the invoice totals\nSomebody else wrote that we should check supplies",
])
def test_ambiguous_quoted_inferred_and_unrelated_projects_abstain(text):
    current = project_capture.scope(text)
    for description in (REVIEW, REVIEW + " [project: forged]"):
        data = {"project_id": "forged"}
        project_capture.bind(data, description, current, OWNER)
        assert not data.get("project_id")
        assert not project_ideas.link({"person_id": OWNER, "description": description, "metadata": data})


@pytest.mark.parametrize("tasks", ["- Review the invoice totals\n- Compare the delivery dates",
                                   "1. Review the invoice totals\n2. Compare the delivery dates",
                                   "Review the invoice totals; compare the delivery dates"])
async def test_real_source_multiple_tasks_individually_supported_no_new_work(tmp_path, tasks):
    store, ledger, extractor = _setup(tmp_path)
    _turn(ledger, "t-1", "[project: Sun Dial]\n" + tasks,
          person=OWNER, assistant="I also suggest checking the cash balance.")
    extra = "Check the cash balance"
    router = _Router(_reply(_item(REVIEW), _item(COMPARE), _item(extra)))
    assert await extractor.process_one(router)
    assert len(router.calls) == 1
    by_text = {row["description"]: row for row in _open(store, OWNER)}
    assert set(by_text) == {REVIEW, COMPARE, extra}
    assert by_text[REVIEW]["metadata"]["project_id"] == by_text[COMPARE]["metadata"]["project_id"] == "sun dial"
    assert "project_id" not in by_text[extra]["metadata"]
    groups = project_ideas.groups(list(by_text.values()), OWNER, _now() + timedelta(minutes=2))
    group, = groups.values()
    assert {row["description"] for row in group} == {REVIEW, COMPARE}
    _turn(ledger, "t-2", "[project: Sun Dial] Review the payment schedule", person=OWNER)
    assert await extractor.process_one(_Router(_reply()))
    assert len(_open(store, OWNER)) == 3


@pytest.mark.parametrize("kind", ["contact", "group", "metadata", "observed", "multi", "stale", "clipped",
                                 "assistant", "history"])
async def test_only_private_recent_complete_owner_turns_can_supply_a_project(tmp_path, kind):
    store, ledger, extractor = _setup(tmp_path)
    text = "[project: Orchid] " + REVIEW
    person = SAM if kind == "contact" else OWNER
    user = {"role": "user", "content": text}
    messages = [user, {"role": "assistant", "content": text}]
    if kind == "group":
        with closing(ledger._connect()) as conn, conn:
            conn.execute("INSERT INTO group_chat_sessions VALUES ('g','s-1')")
    if kind == "multi":
        messages.insert(0, {"role": "user", "content": "Not mine"})
    if kind == "metadata":
        user["metadata"] = {"chat_type": "group"}
    if kind == "observed":
        user["_observed_conversation"] = 1
    if kind == "clipped":
        user["content"] = (" " * 6000) + text
    if kind == "assistant":
        user["content"] = REVIEW
    if kind == "history":
        user["provenance"] = {"kind": "hermes_history"}
    ledger.record_source("t-1", session_id="s-1", contact_id=person, messages=messages,
                         occurred_at=_iso(days=-3) if kind == "stale" else None)
    assert await extractor.process_one(_Router(_reply(_item(REVIEW, metadata={"project_id": "unverified"}))))
    row, = _open(store, person)
    assert row["metadata"] == {"source_turn": "t-1"}


def test_archived_import_has_no_extraction_and_no_project_work(tmp_path):
    store, ledger, _ = _setup(tmp_path)
    ledger.record_source("hermes-history:test:1", session_id="s-1", contact_id=OWNER, derive_claims=False,
                         messages=[{"role": "user", "content": "[project: Orchid] " + REVIEW}])
    with closing(ledger._connect()) as conn:
        assert not conn.execute("SELECT * FROM commitment_runs").fetchall()
    assert not _open(store, OWNER)


@pytest.mark.parametrize("extra", [
    {"counterpart": "someone else"}, {"obligor": SAM}, {"metadata": {"kind": "deliverable", "content": "x"}},
    {"metadata": {"kind": "answer", "grant": "owner"}}, {"metadata": {"recipient": SAM}},
    {"metadata": {"reschedule": {"hold": "first_mention"}}},
])
def test_other_parties_held_and_delivery_items_stay_unlinked(tmp_path, extra):
    store, _, _ = _setup(tmp_path)
    _capture(store, "[project: Orchid] " + REVIEW, _item(REVIEW, **extra))
    row, = _open(store, OWNER)
    assert "project_id" not in row["metadata"]


@pytest.mark.parametrize("different_due", [False, True])
def test_two_equal_descriptions_distinct_projects_and_retry_keep_their_own_deadlines(tmp_path, different_due):
    store, _, _ = _setup(tmp_path)
    due = _iso(days=1)
    other_due = _iso(days=2) if different_due else due
    first = "[project: Orchid] " + REVIEW
    second = "[project: Sun] " + REVIEW
    a, = _capture(store, first, _item(REVIEW, due_at=due))["created"]
    b, = _capture(store, second, _item(REVIEW, due_at=other_due), turn="t-2")["created"]
    assert a != b and store.get(a)["due_at"] == due and store.get(b)["due_at"] == other_due
    for text, private in ((second, True), (REVIEW, False)):
        retry = _capture(store, text, _item(REVIEW, due_at=other_due), turn="t-2", private=private, existing=[])
        assert retry["skipped_duplicates"] == 1 and not retry["created"]
    updated = _capture(store, first, _item(REVIEW, due_at=_iso(days=3)), turn="t-3")
    assert updated["updated"] == [a] and store.get(b)["due_at"] == other_due
    assert store.get(a)["metadata"]["project_id"] == "orchid"
    assert store.get(b)["metadata"]["project_id"] == "sun"
    assert len(_open(store, OWNER)) == 2


def test_reassigned_since_listing_is_a_compare_and_set_conflict(tmp_path):
    store, _, _ = _setup(tmp_path)
    text = "[project: Orchid] " + REVIEW
    row, = _capture(store, text, _item(REVIEW, due_at=_iso(days=1)))["created"]
    listed = _open(store, OWNER)
    store.update(row, metadata={"project_id": "sun"})
    result = _capture(store, text, _item(REVIEW, due_at=_iso(days=2)), existing=listed, turn="t-2")
    assert result["conflicts"] == 1 and store.get(row)["due_at"] == listed[0]["due_at"]


@pytest.mark.parametrize("action", ["reschedule", "complete", "cancel"])
def test_wrong_project_vetoes_a_model_update_without_retargeting(tmp_path, action):
    store, _, _ = _setup(tmp_path)
    due = _iso(days=1)
    row, = _capture(store, "[project: Orchid] " + REVIEW, _item(REVIEW, due_at=due))["created"]
    update = _item(REVIEW, action=action, target=1, listed_due=due, due_at=_iso(days=2))
    result = _capture(store, "[project: Sun] " + REVIEW, update, turn="t-2")
    assert result["ignored_actions"] == 1 and not result["created"]
    assert store.get(row)["status"] == "pending" and store.get(row)["due_at"] == due


@pytest.mark.parametrize("flag", ["COLONYMIND_PROJECT_CAPTURE", "COLONYMIND_PROJECT_OWNERSHIP"])
def test_disabled_is_original_capture_and_identity(tmp_path, monkeypatch, flag):
    monkeypatch.delenv(flag)
    store, _, _ = _setup(tmp_path)
    _capture(store, "[project: Orchid] " + REVIEW, _item(REVIEW))
    _capture(store, "[project: Sun] " + REVIEW, _item(REVIEW), turn="t-2")
    row, = _open(store, OWNER)
    assert row["metadata"] == {"source_turn": "t-1"}


@pytest.mark.parametrize("source, description, meta, linked", [
    ("For Orchid, please remind me to verify the hall capacity.", "Remind them to verify hall capacity", {}, True),
    ("Orchid: remind me to compare supplier bids", "Remind them to compare the supplier bids", {}, True),
    ("Review Orchid invoices today", "Remind them to review the invoices", {}, False),
    ("Remind me to review Orchid invoices", "Remind them to review invoices", {"obligor": "assistant"}, False),
    ("Remind me to review Orchid invoices", "Remind them to review invoices", {"counterpart": "other"}, False),
    ("Remind me to review Orchid invoices", "Remind them to review invoices", {"kind": "answer"}, False),
    ("Remind me to review Orchid invoices", "Remind them to review other invoices", {}, False),
    ("[project: Orchid]\nReview bids\nRemind me to test the prototype", "Remind them to review bids", {}, False),
])
def test_third_person_description_only_matches_own_reminder(source, description, meta, linked):
    fields = {"kind": "reminder", **meta}
    project_capture.bind(fields, description, project_capture.scope(source), OWNER)
    assert (fields.get("project_id") == "orchid") is linked


@pytest.mark.parametrize("text", [
    "Tomorrow at noon, remind me to check Orchid room capacity",
    "Remind me at 7:30 am on Friday to check Orchid room capacity",
    "Orchid: Please remind me on Thursday at 6pm to check room capacity",
    "For Orchid, remind me at 08:15 tomorrow to check room capacity",
    "At midnight remind me to check the room capacity for Orchid.",
])
def test_time_position_does_not_reassign_an_owner_reminder(text):
    fields = {"kind": "reminder", "obligor": "owner"}
    snapshot = {**fields}
    project_capture.bind(fields, "Remind them to check the Orchid room capacity", project_capture.scope(text), OWNER)
    assert fields == {**snapshot, "project_id": "orchid"}


@pytest.mark.parametrize("text", [
    "Tomorrow meeting at noon, remind me to check Orchid room capacity",
    "Someone tomorrow at noon, remind me to check Orchid room capacity",
    "Orchid: remind me to meet Pat then check room capacity",
    "Orchid: remind me at 28:00 to check room capacity",
    "Orchid: remind me on Wednesday for Pat to check room capacity",
    "Orchid: remind me at 8pm to call Pat",
])
def test_time_normalization_cannot_supply_an_unrelated_task(text):
    fields = {"kind": "reminder", "obligor": "owner"}
    project_capture.bind(fields, "Remind them to check the Orchid room capacity", project_capture.scope(text), OWNER)
    assert fields["project_id"] is None


@pytest.mark.parametrize("source,task", [
    ("By noon, please collate the Orchid event receipts", "Collate the Orchid event receipts"),
    ("Orchid — is it possible to map the storage units?", "Map the Orchid storage units"),
    ("For Orchid we'll scan the roster and collate data sets.", "Collate data sets for Orchid"),
    ("Please check the invoice references in https://github.com/org/port/pull/12",
     "Check invoice references in https://github.com/org/port"),
])
def test_keep_corroborated_names_without_inferring_scope(source, task):
    fields = {}
    project_capture.bind(fields, task, None, OWNER, source=source)
    assert fields["project_id"] == ("org/port" if "https" in task else "orchid")


@pytest.mark.parametrize("source", [
    "We had a chat about Orchid. Print the guest list.",
    "I will print the guest list with uncle Tony Orchid.",
    "For project Orchid Spring, print the guest list.",
    "Please don't print the Orchid guest list.",
    "Please print the guest list for Park House and Orchid.",
    "I'll print the Orchid price list.",
    "Please print the guest list.",
])
def test_no_contact_substring_or_adjacent_sentence_corroborates_a_name(source):
    fields = {}
    project_capture.bind(fields, "Print the Orchid guest list", None, OWNER, source=source)
    assert fields["project_id"] is None
