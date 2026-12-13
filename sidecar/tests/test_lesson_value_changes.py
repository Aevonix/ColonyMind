"""An explicit verified substitution can look like a very close paraphrase."""

import pytest
from test_mind_lessons import OWNER, admit, embedder, pinned_clock  # noqa: F401
from test_mind_lessons_night import judged, make, night

from colonymind.mind.lesson_corrections import replaced_value
from colonymind.mind.lessons import served_key

CONFIG = {"quiet_hours": "", "faculties": {"lessons": True, "consolidation": False, "learning": True}}
RULE = {"title": "Returns desk", "kind": "strategy", "signature": "topic:returns",
        "when_to_use": "sorting returns at the returns desk",
        "content": "Place the returns in the bronze tray at the returns desk."}
REVISED = RULE["content"].replace("bronze", "cobalt")
QUESTION = "Where should I put these returns at the returns desk?"
REPLY = "They go in the bronze tray."
CHANGE = "That isn't right. We use the cobalt tray for every return now."


@pytest.mark.parametrize("old,new,value,reply,feedback", [
    (RULE["content"], REVISED, "cobalt tray", REPLY, CHANGE),
    (RULE["content"], REVISED, "cobalt", REPLY, "No, switch to cobalt for every return."),
    ("Book the east wing for training.", "Book the annex lobby for training.",
     "annex lobby", "Training is in the east wing.", "Actually, the annex lobby is our training venue."),
    ("Entregar el informe en Valencia.", "Entregar el informe en Sevilla.",
     "Sevilla", "En Valencia.", "Ahora el informe se entrega en Sevilla."),
    ("Trier les dossiers sur l'étagère bleue.", "Trier les dossiers sur l'étagère rouge.",
     "rouge", "L'étagère bleue.", "Utilise l'étagère rouge pour ces dossiers."),
])
def test_a_quoted_substitution(old, new, value, reply, feedback):
    assert replaced_value(old, new, value, reply=reply, quote=feedback, message=feedback)


@pytest.mark.parametrize("new,value,reply,quote,feedback", [
    (REVISED, "cobalt", REPLY, "That isn't right.", CHANGE),
    (REVISED, "cobalt", "They go in the other tray.", CHANGE, CHANGE),
    (REVISED, "cobalt", "Either bronze or cobalt.", CHANGE, CHANGE),
    (REVISED, "cobalt", REPLY, "the cobalt tray either", "Wrong. It isn't the cobalt tray either."),
    (REVISED, "cobalt", REPLY, "I meant cobalt", "I meant cobaltite instead of that other sample."),
    (REVISED, "cobalt", REPLY, "the cobalt tray", "Do not use: the cobalt tray."),
    (REVISED, "cobalt", REPLY, "the cobalt tray", "Never use, even temporarily, the cobalt tray."),
    (REVISED, "cobalt", REPLY, "the cobalt tray", "Please do not use:\nthe cobalt tray."),
    (REVISED, "cobalt", REPLY, "the cobalt tray", "Would the cobalt tray work?"),
    (REVISED, "cobalt", REPLY, "the cobalt tray", "I haven't decided on the cobalt tray yet."),
    (REVISED, "cobalt", "Never use the bronze tray.", CHANGE, CHANGE),
    (REVISED, "cobalt", "Would you like the bronze tray?", CHANGE, CHANGE),
    (REVISED, "tray", REPLY, CHANGE, CHANGE),
    (REVISED, "cobalt", REPLY, "The cobalt tray.", "The cobalt tray? Never use the cobalt tray."),
    (RULE["content"], "bronze", REPLY, CHANGE, CHANGE),
    (RULE["content"] + " Keep a cobalt tray nearby.", "cobalt", REPLY, CHANGE, CHANGE),
    (REVISED.replace("desk.", "cart."), "cobalt", REPLY, CHANGE, CHANGE),
])
def test_a_fragment_or_an_unrelated_edit_is_insufficient(new, value, reply, quote, feedback):
    assert not replaced_value(RULE["content"], new, value, reply=reply, quote=quote, message=feedback)


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["lexical", "semantic"])
@pytest.mark.parametrize("variant", ["change", "same", "affirmed", "no-value", "unseen", "wrong-turn",
                                    "wrong-text", "other-rule", "other-session", "indirect", "not-quoted",
                                    "negated", "question"])
async def test_only_a_direct_change_to_the_served_lesson_replaces_it(tmp_path, monkeypatch, scorer, variant):
    feedback = CHANGE if variant != "affirmed" else "Exactly, that's right. Cobalt is a label color."
    if variant == "negated":
        feedback = "Do not use: the cobalt tray at the returns desk."
    if variant == "question":
        feedback = "Could you check whether the cobalt tray is available?"
    reply = REPLY if variant != "indirect" else "I'll look for the tray."

    def answer(prompt):
        vote = judged(prompt, feedback, feedback, "right" if variant == "affirmed" else "wrong")
        op = {**RULE, "op": "supersede", "lesson_id": first.id, "cites": [vote["turn"]],
              "quote": "That isn't right." if variant == "not-quoted" else feedback,
              "content": RULE["content"] if variant == "same" else REVISED}
        if variant != "no-value":
            op["corrected_value"] = "cobalt"
        return {"verdicts": [vote], "ops": [op]}

    fx = make(tmp_path, monkeypatch, answer, config=CONFIG)
    try:
        rules = fx.mind.lessons
        if scorer == "semantic":
            async def close(text, others):
                return [0.98] * len(others)
            rules.scorer = close
        first = admit(fx, fields=RULE)
        if variant != "unseen":
            rules.record_use(session_id="other" if variant == "other-session" else "office",
                             lesson_ids=["L-different" if variant == "other-rule" else first.id],
                             turn_id="prior" if variant == "wrong-turn" else "question",
                             served=served_key("unrelated" if variant == "wrong-text" else QUESTION))
        fx.turn("question", OWNER, "office", QUESTION, reply)
        fx.shift(minutes=1)
        fx.turn("feedback", OWNER, "office", feedback)
        result = await night(fx)
        assert not result["errors"] and result["calls"] == 1
        [current] = rules.all()
        if variant == "change":
            assert current.content == REVISED and current.supersedes == first.id
            assert rules.get(first.id).status == "superseded"
            assert "turn:feedback" not in rules.get(first.id).evidence
            assert rules.tally()[first.id]["losses"] == 1
            assert result["counts"]["lessons_superseded"] == 1
        else:
            assert current.id == first.id and current.content == RULE["content"]
            assert result["counts"]["lessons_witnessed"] == 1
    finally:
        fx.store.close()
