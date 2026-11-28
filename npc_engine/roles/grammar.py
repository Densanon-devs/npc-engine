"""The story grammar: the Master Taxonomy of Stories & Quests (data/story_grammar/taxonomy.yaml,
imported from docs/reference/) plus Anima's own rules for using it (quest_rules.yaml).

`frame(quest)` reads an authored quest as the grammar sees it: which objective types (Q) its
steps are, what world property they change, the structure (S), modifiers (X), the giver's
motivation (M) and the arc (A) it serves, and what a resolution opens next. Everything is
derived from the quest's own words -- no model, no randomness.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

DATA = Path(__file__).resolve().parents[2] / "data" / "story_grammar"


@dataclass
class QuestFrame:
    quest_id: str
    objectives: list[str]          # one Q code per step (the primary first)
    primary: str                   # the quest's defining objective type
    changes: str                   # the world property the primary objective changes
    structure: str                 # S code
    modifiers: list[str]           # X codes
    motive: str                    # M code
    arc: str                       # A code
    next_objective: str            # Q code a resolution tends to open (section 16)
    report: str                    # what the giver says when told it's done

    def as_dict(self) -> dict:
        return {"objectives": self.objectives, "primary": self.primary, "changes": self.changes,
                "structure": self.structure, "modifiers": self.modifiers, "motive": self.motive,
                "arc": self.arc, "next": self.next_objective}


class Grammar:
    def __init__(self, taxonomy: dict, rules: dict):
        self.taxonomy = taxonomy
        self.rules = rules
        self._by_code: dict[str, dict] = {}
        for layer, items in taxonomy.items():
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and "id" in it:
                        self._by_code[it["id"]] = dict(it, layer=layer)
        self._cues = {q: re.compile(rf"\b(?:{r['cues']})\b") for q, r in rules["quest_types"].items()}
        self._mods = {x: re.compile(rf"\b(?:{pat})\b") for x, pat in rules.get("modifiers", {}).items()}
        self._verbs = {alt.split(" ")[0] for r in rules["quest_types"].values() for alt in r["cues"].split("|")
                       if alt and alt[0].isalpha()} | {"join", "bring", "help", "stop", "take", "go"}

    def get(self, code: str) -> Optional[dict]:
        return self._by_code.get(code)

    def name(self, code: str) -> str:
        it = self._by_code.get(code)
        return it.get("name") or it.get("shape") or code if it else code

    def layer(self, name: str) -> list[dict]:
        return list(self.taxonomy.get(name, []))

    def classify(self, text: str) -> list[tuple[str, int]]:
        """Objective types cued in `text`, strongest first (cue hits, then position)."""
        t = text.lower()
        hits = []
        for q, rx in self._cues.items():
            found = list(rx.finditer(t))
            if found:
                longest = max(len(m.group(0)) for m in found)
                hits.append((q, len(found), longest, found[0].start()))
        # more hits, then the more specific (longer) cue -- "find out why" over "find" -- then first
        hits.sort(key=lambda h: (-h[1], -h[2], h[3]))
        return [(q, n) for q, n, _, _ in hits]

    def _commands(self, text: str) -> str:
        """The sentences that tell the player what to do ("Clear it out.", "Find out why."):
        those opening on a verb some cue starts with."""
        out = []
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            first = (re.findall(r"[a-z]+", sent.lower()) or [""])[0]
            if first in self._verbs:
                out.append(sent)
        return " ".join(out)

    def frame(self, quest: dict) -> QuestFrame:
        desc = str(quest.get("description", ""))
        steps = [str(o) for o in quest.get("objectives") or []]
        # The description names what the quest is for; steps are how. Primary = strongest cue in
        # the description, else in the steps; each step gets its own type where one is cued.
        ranked = self.classify(self._commands(desc)) or self.classify(desc) or self.classify(" ".join(steps))
        primary = ranked[0][0] if ranked else "Q36"
        chain = []
        for st in steps:
            c = self.classify(st)
            q = c[0][0] if c else None
            if q and q not in chain:
                chain.append(q)
        if primary in chain:
            chain.remove(primary)
        objectives = [primary] + chain
        rule = self.rules["quest_types"].get(primary, {})
        qinfo = self.get(primary) or {}
        everything = (desc + " " + " ".join(steps)).lower()
        mods = [x for x, rx in self._mods.items() if rx.search(everything)]
        structure = "S01" if len(steps) > 1 else "S02" if not steps else "S01"
        return QuestFrame(
            quest_id=str(quest.get("id", "")),
            objectives=objectives,
            primary=primary,
            changes=qinfo.get("changes", ""),
            structure=structure,
            modifiers=mods,
            motive=rule.get("motive", "M13"),
            arc=rule.get("arc", "A01"),
            next_objective=rule.get("next", "Q36"),
            report=rule.get("report", self.rules.get("default_report", "It's done? Thank you.")),
        )


@lru_cache(maxsize=1)
def load(data_dir: str = str(DATA)) -> Grammar:
    d = Path(data_dir)
    with open(d / "taxonomy.yaml", encoding="utf-8") as f:
        taxonomy = yaml.safe_load(f)
    with open(d / "quest_rules.yaml", encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    return Grammar(taxonomy, rules)
