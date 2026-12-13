"""One bounded correction of a challenged private pair, followed by a fresh review.

A reviewer can identify a disputed claim or an absent source detail. Neither
review prose nor worker suggestions specify work. A replacement always has
the original template and target. No free text from the first judgment is
passed to the next reviewer.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from colonymind.config import env_bool

MARKER = "project_repair"
RESUMED = "project_resume"
FIRST_REVIEW = 2
REWRITE = 3
RECHECK = 4


def enabled():
    return env_bool("COLONYMIND_PROJECT_REPAIR")


def reused(plan, receipt):
    """Never recycle a receipt from a predecessor after a source update."""
    from .ideas import digest

    resumed = plan.context["idea"].get(RESUMED)
    return bool(resumed and receipt and digest(receipt) in resumed["receipts"])


def hint(independent):
    options = "'repair: part 1' or 'repair: part 2'" if independent else "'repair: part 2'"
    scope = "one part" if independent else "part 2 alone"
    return (
        "Only with status concern, you may add one optional line. "
        f"If exactly {scope} has an incorrect claim that can be fixed entirely from the excerpts, "
        f"quote the incorrect words in that claim line and add {options} for the affected part. "
        "If one source needs additional facts, use 'repair: await S1' with the actual source label instead. "
        "Omit repair for an owner decision, unclear scope, outside work or multiple issues."
    )


def choice(fields, *, independent, count):
    """Only a validated first concern may select a bounded continuation."""
    if fields.get("status") != "concern":
        return None
    value = fields.get("repair", "")
    if value == "part 2" or (independent and value == "part 1"):
        return value
    if re.fullmatch(r"await S[1-9]", value) and int(value[-1]) <= count:
        return value
    return None


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


@dataclass(frozen=True)
class Edit:
    part: int
    claim: str
    original: dict

    @classmethod
    def requested(cls, fields, parts, independent):
        option = choice(fields, independent=independent, count=0)
        if not option:
            return None
        index = int(option[-1]) - 1
        return cls(index, fields[f"claim {index + 1}"], parts[index])

    def step(self, steps, index):
        """Only the two controller-defined slots after the original review."""
        return steps[{REWRITE: self.part, RECHECK: FIRST_REVIEW}[index]]

    def disputed_fields(self):
        return [k for k, value in self.original["content"].items() if self.claim in value]

    def brief(self):
        """Keep the unrelated branch, reviewer prose and owner decision private."""
        return (
            "Replace the disputed claim in the previous draft. Return a complete corrected deliverable "
            "in the same template, with fresh verification against its target. Do not repeat the disputed "
            "claim. If the evidence is insufficient, block rather than inventing a fix.",
            json.dumps({"previous": self.original["content"], "disputed": self.claim}, ensure_ascii=False),
        )

    def focus(self):
        names = " or ".join(self.disputed_fields())
        return f"For claim {self.part + 1}, quote the decisive detail from the {names} field."

    def corrected(self, fields):
        # A title change, moving the disputed text to another field, or a
        # punctuation-only change cannot count as a repair.
        disputed = words(self.claim)
        content = self.original["content"]
        return bool(disputed and self.disputed_fields()
                    and all(disputed not in words(fields.get(k, "")) for k in (*content, "result"))
                    and all(words(fields.get(k, "")) != words(content[k]) for k in self.disputed_fields()))

    def challenged(self, fields, parts):
        """Consistency must cite new evidence in the affected field."""
        if fields.get("status") != "consistent":
            return True  # A second concern always stops.
        quote = fields.get(f"claim {self.part + 1}", "")
        changed = parts[self.part]["content"]
        return (any(quote in changed[k] for k in self.disputed_fields())
                and all(words(quote) not in words(v) for v in self.original["content"].values()))

    def effective(self, reports):
        """The original and its challenged replacement remain sealed separately."""
        pair = reports[:FIRST_REVIEW]
        pair[self.part] = reports[REWRITE]
        return [*pair, reports[RECHECK]]
