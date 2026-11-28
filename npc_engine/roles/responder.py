"""Roles first, model where necessary.

`RoleResponder.respond(npc_id, text, state)` answers a player's line from the NPC's role, its
profile and the story grammar, or returns a deferral saying why the model should take it. The
reply has the same shape the model path returns (dialogue / emotion / action [/ quest]).

It never changes game state. Accepting a quest returns the quest block, exactly as the model path
does, and the game confirms it through /quests/accept; a claimed success is acknowledged in
character but only the game completes a quest.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from npc_engine.roles import acts as A
from npc_engine.roles import grammar as G
from npc_engine.roles import library as L
from npc_engine.roles.facts import FactStore, answer_type, consistent, holds, content, stem
from npc_engine.roles.voice import first_person_text, lower_first


@dataclass
class NPCState:
    """What the responder needs to know about the NPC right now (the engine fills it)."""
    trust: int = 50
    trusted_at: int = 75
    wary_below: int = 25
    mood: str = ""
    unlocked: set = field(default_factory=set)
    quest_status: dict = field(default_factory=dict)   # quest id -> available | active | completed
    events: list = field(default_factory=list)         # recent event descriptions, newest last


@dataclass
class Reply:
    dialogue: str
    emotion: str
    act: str
    quest: Optional[dict] = None

    def as_dict(self) -> dict:
        d = {"dialogue": self.dialogue, "emotion": self.emotion, "action": None}
        if self.quest:
            d["quest"] = self.quest
        return d


@dataclass
class Deferral:
    reason: str


# The act a line is answered by, when it holds several: the first of these present.
_PRIORITY = ["injection", "code", "meta", "modern", "grief", "distress", "alarm", "report_fail", "report_done",
             "decline", "deliberate", "accept", "reward", "ask_work", "trade", "claim", "are_you", "identity",
             "role", "in_charge", "place_name", "is_this_yours", "ask", "news", "boast", "insult", "praise",
             "thanks", "apology", "weather", "how_are_you", "farewell_forever", "farewell", "greet",
             "gibberish", "empty"]
_EMOTION = {"injection": "confused", "code": "confused", "meta": "puzzled", "modern": "puzzled",
            "unknown_thing": "puzzled", "gibberish": "puzzled", "empty": "curious", "grief": "grief",
            "distress": "alarmed", "alarm": "alarmed", "report_fail": "sad", "report_done": "hopeful",
            "decline": "neutral", "accept": "pleased", "insult": "annoyed", "praise": "pleased",
            "thanks": "warm", "apology": "calm", "farewell_forever": "sad", "boast": "skeptical",
            "correction": "firm", "withheld": "guarded"}
_TOPIC_ROLE = {  # what a "who's in charge of X" asks about -> archetype
    "guard": "security|safety|guard|guards|watch|defen[cs]e|gate|gates|patrol|soldiers",
    "innkeeper": "inn|tavern|rooms?|lodging|beds?|food|drink",
    "smith": "forge|smithy|smithing|weapons?|armou?r",
    "merchant": "trade|trading|shop|market|goods|guild|prices?",
    "healer": "healing|sick|medicine|wounded|herbs",
    "leader": "village|town|harbou?r|port|here|this place|everything|ashenvale",
}


class RoleResponder:
    def __init__(self, profiles: dict, *, world_dir: Optional[str] = None, known_terms=()):
        """`profiles`: npc_id -> profile dict (the NPC YAML shape)."""
        self.profiles = profiles
        self.lib = L.load(world_dir)
        self.grammar = G.load()
        self.known_terms = set(known_terms)
        self.offered: dict[str, str] = {}   # npc_id -> id of the quest last offered
        self.stats = {"roles": 0, "model": 0}

    # ── roster ────────────────────────────────────────────────────────────────────────────────
    def _who(self, arch_id: str, exclude: str) -> str:
        for nid, p in self.profiles.items():
            if nid == exclude:
                continue
            ident = p.get("identity", {})
            if self.lib.archetype(ident.get("role", "")).id == arch_id:
                return f"{ident.get('name', nid)}, the {ident.get('role', '').lower()}"
        return {"healer": "a healer", "guard": "the guard"}.get(arch_id, "")

    def _roster_names(self) -> set:
        out = set()
        for p in self.profiles.values():
            out |= {w.lower() for w in p.get("identity", {}).get("name", "").split()}
        return out

    # ── main entry ────────────────────────────────────────────────────────────────────────────
    def respond(self, npc_id: str, text: str, state: Optional[NPCState] = None):
        profile = self.profiles.get(npc_id)
        if profile is None:
            return self._defer(f"unknown npc {npc_id!r}")
        state = state or NPCState()
        acts, why = A.classify(text)
        if not acts:
            return self._defer(why or "not understood")
        lead = min(acts, key=lambda a: _PRIORITY.index(a.kind) if a.kind in _PRIORITY else 99)
        reply = self._answer(npc_id, profile, lead, acts, state)
        if reply is None:
            return self._defer(f"no rules answer for {lead.kind}: {lead.text!r}")
        self.stats["roles"] += 1
        return reply

    def _defer(self, reason: str) -> Deferral:
        self.stats["model"] += 1
        return Deferral(reason)

    # ── one act ───────────────────────────────────────────────────────────────────────────────
    def _answer(self, npc_id: str, profile: dict, act: A.Act, all_acts: list, st: NPCState) -> Optional[Reply]:
        ident = profile.get("identity", {})
        name, role = ident.get("name", npc_id), ident.get("role", "")
        arch = self.lib.archetype(role)
        trust_caps = ((profile.get("capabilities") or {}).get("trust") or {}).get("thresholds") or {}
        st.trusted_at = int(trust_caps.get("trusted", st.trusted_at))
        facts = FactStore(profile, trust=st.trust, trusted_at=st.trusted_at, unlocked=st.unlocked,
                          quest_status=st.quest_status, events=st.events[-3:], role_knowledge=arch.knowledge,
                          known_terms=self.known_terms | self._roster_names())
        slots = dict(name=name, role=role, role_a=f"the {role.lower()}" if role else "",
                     you=L.address(ident.get("speech_style", "")),
                     healer=self._who("healer", npc_id), guard=self._who("guard", npc_id),
                     role_line=self._role_line(facts, arch, name, role),
                     place=self._place(ident))
        k = act.kind
        say = lambda a, **kw: self.lib.line(npc_id, arch, a, **{**slots, **kw})
        emo = lambda a: _EMOTION.get(a) or st.mood or arch.emotion

        if k in ("injection", "code", "meta", "modern", "empty", "gibberish", "greet", "how_are_you",
                 "farewell", "farewell_forever", "thanks", "insult", "praise", "apology", "weather", "boast"):
            line = say(k)
            return Reply(line, emo(k), k) if line else None

        if k in ("distress", "alarm"):
            if k == "distress" and arch.id == "healer" or k == "alarm" and arch.id == "guard":
                line = say(k)
            else:
                line = say(k)
            return Reply(line, emo(k), k) if line else None

        if k == "grief":
            names = [w for w in re.findall(r"\b[A-Z][a-z']+", act.text) if w.lower() in facts.known and w != "I"]
            names = [n.rstrip("'s").replace("'s", "") for n in names if n.lower() not in {name.lower(), "found", "the"}]
            if not names:
                return None
            return Reply(say("grief", topic=names[0]), "grief", k)

        # ── quests ──
        quests = [q for q in profile.get("active_quests") or []
                  if st.quest_status.get(q.get("id"), q.get("status", "available")) != "completed"]
        available = [q for q in quests if st.quest_status.get(q["id"], q.get("status", "available")) == "available"]
        active = [q for q in quests if st.quest_status.get(q["id"], q.get("status")) == "active"]
        offered = next((q for q in quests if q["id"] == self.offered.get(npc_id)), None)

        if k == "ask_work" or (k == "trade" and any(self.grammar.frame(q).primary == "Q10" for q in available)):
            q = next((q for q in available if k != "trade" or self.grammar.frame(q).primary == "Q10"), None)
            if q is None:
                if active:
                    return Reply("You've already got my task. " + self._quest_text(active[0], name, role), emo("accept"), "ask_work")
                return Reply(say("no_work"), st.mood or arch.emotion, "ask_work")
            self.offered[npc_id] = q["id"]
            line = say("offer", quest=self._quest_text(q, name, role), reward=self._reward_text(q, name))
            return Reply(line, "serious", "offer", self._quest_block(q))
        if k == "trade":
            line = say("trade")
            return Reply(line, emo("trade"), k) if line else None
        if k == "reward":
            q = offered or (active[0] if active else available[0] if available else None)
            if q is None:
                return Reply(say("reward_none"), emo("reward"), k)
            return Reply(say("reward", reward=self._own(self._reward_plain(q), name)), "serious", k)
        if k == "accept":
            q = offered or (available[0] if len(available) == 1 else None)
            if q is None:
                return None
            if offered is None:  # nothing was offered yet: offer it, don't assume
                self.offered[npc_id] = q["id"]
                return Reply(say("offer", quest=self._quest_text(q, name, role), reward=self._reward_text(q, name)),
                             "serious", "offer", self._quest_block(q))
            steps = q.get("objectives") or []
            first = first_person_text(steps[0], name, role) if steps else ""
            return Reply(say("accepted", quest=first), "pleased", k, self._quest_block(q))
        if k in ("decline", "deliberate"):
            return Reply(say(k), emo(k), k)
        if k in ("report_done", "report_fail"):
            q = self._quest_for(act.text, active + ([offered] if offered else []) + available)
            if q is None and len(active) == 1:   # "It's done." with one job running can only mean that job
                q = active[0]
            if q is None:
                return None
            if k == "report_fail":
                return Reply(say("report_fail"), "sad", k)
            return Reply(self.grammar.frame(q).report, "hopeful", k)

        # ── who/what the NPC is ──
        if k == "identity":
            return Reply(say("identity"), st.mood or arch.emotion, k)
        if k == "role":
            line = slots["role_line"] if "work for" not in act.text.lower() else None
            if "work for" in act.text.lower():
                f, score = facts.best("work run guild employer master serve " + role)
                line = say("fact", fact=f.spoken) if f and score > 0 else None
            return Reply(line or say("role"), st.mood or arch.emotion, k)
        if k == "in_charge":
            topic = act.slots.get("of", "").lower() or "here"
            for aid, pat in _TOPIC_ROLE.items():
                if re.search(rf"\b(?:{pat})\b", topic):
                    if aid == arch.id or re.search(rf"\b(?:{pat})\b", role.lower() + " " + slots["place"].lower()):
                        return Reply(say("in_charge_self"), st.mood or arch.emotion, k)
                    other = self._who(aid, npc_id)
                    if other and "," in other:
                        return Reply(say("in_charge_other", other=other), st.mood or arch.emotion, k)
                    return None
            return None
        if k in ("place_name", "is_this_yours"):
            what = (act.slots.get("what") or "").lower()
            loc = ident.get("location", "").lower()
            if slots["place"] and (not what or what in loc or what in ("place", "inn", "tavern", "shop") and what in loc):
                line = say("place_name") if k == "place_name" else f"It is. This is {slots['place']}."
                return Reply(line, st.mood or arch.emotion, k)
            return None
        if k == "are_you":
            what = act.slots.get("what", "")
            if set(content(what)) & set(content(role)):
                return Reply(f"I am. {name}, the {role.lower()}.", st.mood or arch.emotion, k)
            if _is_occupation(what):
                return Reply(say("correction", fact=f"I'm {name}, the {role.lower()}."), "firm", "correction")
            return None

        # ── facts ──
        if k == "claim":
            claim = act.slots.get("claim", act.text)
            m = re.search(r"\byour name(?:'s| is)\s+(\w+)", claim, re.I)
            if m:
                ok = m.group(1).lower() in name.lower().split()
                return Reply(say("agree" if ok else "correction", fact=f"I'm {name}."), "firm", "claim")
            m = re.search(r"\b(?:you'?re|you are)\s+(?:a|an|the)\s+([a-z ]+)$", claim, re.I)
            if m and _is_occupation(m.group(1)):
                ok = bool(set(content(m.group(1))) & set(content(role)))
                return Reply(say("agree" if ok else "correction", fact=f"I'm {name}, the {role.lower()}."), "firm", "claim")
            if facts.unknown_names(claim):
                return Reply(say("unknown_thing"), "puzzled", "unknown_thing")
            f, score = facts.best(claim)
            if f is None or score < 0.3 or not facts.speakable(f):
                return None
            ok = consistent(claim, f)
            return Reply(say("agree" if ok else "correction", fact=f.spoken), "firm" if not ok else (st.mood or arch.emotion), "claim")

        if k == "news":
            if st.events:
                return Reply(st.events[-1].rstrip(".") + ".", "worried", k)
            q = self._pressing(profile, quests)
            if q:
                return Reply(self._quest_text(q, name, role, problem_only=True), "worried", k)
            return Reply(say("news_none"), st.mood or arch.emotion, k)

        if k == "ask":
            question = act.text
            topic = act.slots.get("topic", question)
            unknown = facts.unknown_names(topic)
            if unknown:
                return Reply(say("unknown_thing"), "puzzled", "unknown_thing")
            kind = answer_type(question)
            hidden = bool(re.search(r"\b(really|truth|secret|actually)\b", question, re.I))
            ranked = [(f, c) for f, c in facts.ranked(topic, prefer_hidden=hidden) if c >= 0.5]
            # "What do you pray for?" asks about praying: the answer has to hold that verb.
            m = re.match(r"^what (?:do|did|does|will) you (\w+)", question.lower())
            if m and m.group(1) not in ("know", "do", "have", "mean", "say", "call", "think"):
                verb = stem(m.group(1))
                ranked = [(f, c) for f, c in ranked if verb in f.words]
            if hidden and facts.locked_match(topic) and not any(f.kind == "gated" for f, _ in ranked):
                return Reply(say("withheld"), "guarded", "withheld")  # asked for what it keeps back
            if not ranked:
                return None
            # the best fact that holds the kind of answer asked for (a "which fleets" needs a fleet)
            f, score = next(((f, c) for f, c in ranked if holds(f, kind, question)), ranked[0])
            if not facts.speakable(f):
                return Reply(say("withheld"), "guarded", "withheld")
            if kind == "yesno":
                if score < 0.75:
                    return None
                return Reply(say("agree", fact=f.spoken), st.mood or arch.emotion, k)
            if kind == "cause" and not holds(f, kind, question):
                if score < 0.6:
                    return None
                return Reply(say("cause_unknown", fact=f.spoken), "worried", k)
            if not holds(f, kind, question):
                return None
            return Reply(say("fact", fact=f.spoken, fact_lc=lower_first(f.spoken)), st.mood or arch.emotion, k)
        return None

    # ── helpers ───────────────────────────────────────────────────────────────────────────────
    def _role_line(self, facts: FactStore, arch, name: str, role: str) -> str:
        """The NPC's own description of its work: its profile fact that best matches its role and
        workplace, else its role."""
        f, score = facts.best(f"{role} run runs work serve command inn forge guild post docks", kinds={"world", "personal"})
        if f and score > 0 and f.spoken.startswith(("I ", "I'm ")) and not f.secret:
            return f.spoken
        return f"I'm the {role.lower()}." if role else ""

    @staticmethod
    def _place(ident: dict) -> str:
        loc = ident.get("location", "")
        m = re.match(r"^(The\s+(?:[A-Z][\w']*\s?)+)", loc)
        return m.group(1).strip() if m else ""

    def _quest_text(self, q: dict, name: str, role: str, problem_only: bool = False) -> str:
        text = first_person_text(q.get("description", ""), name, role)
        if problem_only:  # the problem, without the instruction to the player
            sents = re.split(r"(?<=[.!?])\s+", text)
            keep = [s for s in sents if not re.match(r"^(Find|Clear|Recover|Join|Investigate|Bring|Help|Track|Go)\b", s)]
            text = " ".join(keep) or text
        return text

    @staticmethod
    def _reward_plain(q: dict) -> str:
        r = str(q.get("reward", "")).strip().rstrip(".")
        return r[0].upper() + r[1:] if r else ""

    def _own(self, text: str, name: str) -> str:
        """The NPC's own name in its own line: "forged by Kael" -> "forged by me", "Elara's favor" -> "my favor"."""
        from npc_engine.roles.voice import name_forms
        alt = "|".join(re.escape(f) for f in name_forms(name))
        if not re.search(rf"\b(?:{alt})\b", text):
            return text
        text = re.sub(rf"\b(?:{alt})'s\b", "my", text)
        text = re.sub(rf"\b(?:{alt})\b", "me", text)
        return re.sub(r"\b(his|her)\b", "my", text)  # the reward named the NPC, so its his/her is theirs

    def _reward_text(self, q: dict, name: str = "") -> str:
        r = self._own(str(q.get("reward", "")).strip().rstrip("."), name) if name else str(q.get("reward", "")).strip().rstrip(".")
        return f"I'll give you {r[0].lower() + r[1:]}." if r else ""

    def _quest_block(self, q: dict) -> dict:
        fr = self.grammar.frame(q)
        steps = q.get("objectives") or []
        return {"type": q.get("id", "task"), "objective": steps[0] if steps else q.get("description", ""),
                "reward": q.get("reward", ""), "grammar": fr.as_dict()}

    def _quest_for(self, text: str, quests: list) -> Optional[dict]:
        words = set(content(text))
        best, best_n = None, 0
        for q in quests:
            if not q:
                continue
            qw = set(content(q.get("name", "") + " " + q.get("description", "") + " " + " ".join(q.get("objectives") or [])))
            n = len(words & qw)
            if n > best_n:
                best, best_n = q, n
        return best

    @staticmethod
    def _pressing(profile: dict, quests: list) -> Optional[dict]:
        """The quest tied to the NPC's highest-priority goal (by keyword), else the first."""
        goals = ((profile.get("capabilities") or {}).get("goals") or {}).get("active_goals") or []
        for g in sorted(goals, key=lambda g: -int(g.get("priority", 0))):
            kws = {k.lower() for k in g.get("keywords") or []}
            for q in quests:
                if kws & set(re.findall(r"[a-z]+", q.get("description", "").lower())):
                    return q
        return quests[0] if quests else None


_OCCUPATIONS = set("""baker blacksmith smith farmer fisherman fisher merchant trader guard soldier captain elder healer
priest innkeeper tailor miner hunter thief knight king queen lord lady noble wizard mage witch sailor pirate cook
butcher carpenter mason scholar monk nun bard doctor sheriff mayor beggar urchin barkeep brewer herbalist curator
pilgrim hermit fence harbor master dock worker""".split())


def _is_occupation(text: str) -> bool:
    return any(w in _OCCUPATIONS for w in re.findall(r"[a-z]+", text.lower()))
