"""Quests out of consequences (the taxonomy's section 16): "quests emerge from problems in the world;
their resolutions change the world and lead to further stories."

`follow_up(quest, giver_id, profiles)` reads a resolved quest through the grammar, takes the
objective type its resolution tends to open (quest_rules.yaml `next`), and proposes that quest to
the NPC whose goals it touches most -- the giver or someone else, which is how one quest becomes a
chain across the cast. Dramatic conflict D50, "success that creates a new problem".

It only proposes. Adding the quest is the game's or the Story Director's call.
"""
from __future__ import annotations

import re
from typing import Optional

from npc_engine.roles import grammar as G


def _subject(quest: dict) -> str:
    """The resolved quest, by its title."""
    return str(quest.get("name") or quest.get("id", "task")).strip()


def _touch(profile: dict, text: str) -> int:
    goals = ((profile.get("capabilities") or {}).get("goals") or {}).get("active_goals") or []
    words = set(re.findall(r"[a-z]+", text.lower()))
    return sum(int(g.get("priority", 1)) for g in goals for k in g.get("keywords") or [] if k.lower() in words)


def follow_up(quest: dict, giver_id: str, profiles: dict, grammar: Optional[G.Grammar] = None) -> Optional[dict]:
    g = grammar or G.load()
    frame = g.frame(quest)
    nxt = frame.next_objective
    tpl = (g.rules.get("follow_ups") or {}).get(nxt)
    if not tpl:
        return None
    subject = _subject(quest)
    text = tpl["text"].format(subject=subject, giver=giver_id)
    # Who carries it: the NPC whose goals this touches most; the giver wins ties.
    scope = f"{quest.get('description', '')} {' '.join(quest.get('objectives') or [])} {text}"
    ranked = sorted(profiles, key=lambda nid: (-_touch(profiles[nid], scope), nid != giver_id, nid))
    owner = ranked[0] if ranked else giver_id
    if _touch(profiles.get(owner, {}), scope) == 0:
        owner = giver_id
    info = g.get(nxt) or {}
    return {
        "id": f"{quest.get('id', 'quest')}__{nxt.lower()}",
        "name": tpl["name"].format(subject=subject),
        "description": text,
        "status": "available",
        "reward": "",
        "objectives": [s.format(subject=subject) for s in tpl.get("steps") or []],
        "given_by": owner,
        "grammar": {"objectives": [nxt], "primary": nxt, "changes": info.get("changes", ""),
                    "conflict": "D50", "follows": quest.get("id"), "follows_type": frame.primary},
    }
