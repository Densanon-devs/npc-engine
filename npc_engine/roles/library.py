"""The role library: which archetype an NPC is, and the lines that archetype says.

data/roles/roles.yaml holds the archetypes; a world may add or override them in <world>/roles.yaml.
Lines rotate per NPC and act, so the same line never comes twice running -- deterministic, no
randomness, the same conversation gives the same replies.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import yaml

DATA = Path(__file__).resolve().parents[2] / "data" / "roles" / "roles.yaml"
_GENDERED = {"sir", "miss", "mister", "lady", "madam", "ma'am", "lad", "lass", "son", "boy", "girl"}


class Archetype:
    def __init__(self, spec: dict, default: dict):
        self.id = spec.get("id", "default")
        self.match = re.compile(rf"\b(?:{spec['match']})\b", re.I) if spec.get("match") else None
        self.emotion = spec.get("emotion", default.get("emotion", "neutral"))
        self.knowledge = list(spec.get("knowledge") or [])
        self.acts = dict(default.get("acts") or {})
        self.acts.update(spec.get("acts") or {})


class Library:
    def __init__(self, data: dict):
        self.default = data.get("default") or {}
        self.archetypes = [Archetype(a, self.default) for a in data.get("archetypes") or []]
        self.fallback = Archetype({"id": "default"}, self.default)
        self._turn: dict = defaultdict(int)

    def archetype(self, role: str) -> Archetype:
        for a in self.archetypes:
            if a.match and a.match.search(role or ""):
                return a
        return self.fallback

    def line(self, npc_id: str, arch: Archetype, act: str, **slots) -> Optional[str]:
        options = arch.acts.get(act)
        if not options:
            return None
        key = (npc_id, act)
        # Skip options whose placeholders can't be filled.
        usable = [o for o in options if all(slots.get(k) not in (None, "") for k in re.findall(r"\{(\w+)\}", o) if k != "you")]
        if not usable:
            return None
        text = usable[self._turn[key] % len(usable)]
        self._turn[key] += 1
        slots.setdefault("you", "")
        out = text.format(**{k: ("" if v is None else v) for k, v in slots.items()})
        return re.sub(r"\s+", " ", out).replace(" .", ".").strip()


def address(speech_style: str) -> str:
    """A term of address from the profile's speech_style ("Uses 'dear', 'love'..."): the first
    quoted word that isn't gendered (the player's gender is unknown). Returned with its comma."""
    for term in re.findall(r"'([^']+)'", speech_style or ""):
        if term.lower() not in _GENDERED and len(term) < 20:
            return ", " + term
    return ""


def load(world_dir: Optional[str] = None) -> Library:
    with open(DATA, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if world_dir:
        extra = Path(world_dir) / "roles.yaml"
        if extra.exists():
            with open(extra, encoding="utf-8") as f:
                w = yaml.safe_load(f) or {}
            ids = {a["id"]: i for i, a in enumerate(data["archetypes"])}
            for a in w.get("archetypes") or []:
                if a.get("id") in ids:
                    base = data["archetypes"][ids[a["id"]]]
                    base.setdefault("acts", {}).update(a.get("acts") or {})
                    for k in ("match", "emotion", "knowledge"):
                        if k in a:
                            base[k] = a[k]
                else:
                    data["archetypes"].insert(0, a)
            if w.get("default"):
                data["default"].setdefault("acts", {}).update(w["default"].get("acts") or {})
    return Library(data)
