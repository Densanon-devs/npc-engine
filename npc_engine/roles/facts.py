"""What an NPC knows and may say: retrieval over its profile, gated by trust, with no model.

A fact answers a question only when it covers the question's specific words AND holds the kind of
answer asked for (a "who" needs a person, "how many" a number, "where" a place, "what's it called"
a name). Otherwise there is no rules answer and the line goes to the model -- a near-miss fact
read out as an answer is the false positive this layer exists to avoid.

Facts the NPC keeps to itself are respected: knowledge_gate facts need their trust/quest
requirements, and personal facts written as secrets ("Secretly...", "told no one") need the trust
capability's top tier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from npc_engine.roles.voice import first_person

_STOP = set("""
a an the and or but of to in on at by for with from as is are was were be been being am do does did done have has had
i you he she it we they me him her us them my your his its our their this that these those there here what who whom whose
which when where why how about tell know any some please can could would should will shall may might must just also
very really much many more most so then than too again ever still yet ok okay oh hey ya yeah really
get got only just never
""".split())
# Words too general to count as a match on their own.
_GENERIC = set("""
village town city place people person thing things time day night year years today something anything everything
someone anyone way lot man woman here there world land area good bad old new big little long great kind sort
""".split())
# Concepts: different surface words, same meaning, on both sides of the match.
_CONCEPTS = {
    "learn": "taught teach teaches teaching learn learned learnt learning trained train apprenticed",
    "smith": "forge forging forged smith smithing blacksmith metalwork",
    "heal": "heal healing healer healed medicine remedy remedies cure herbal",
    "guard": "guard guards soldier soldiers watch watchmen patrol patrols troops",
    "inn": "inn tavern alehouse pub",
    "founded": "founded founding history origin origins settled settlers",
    "kin": "parents parent family mother father mom dad kin relatives",
    "goods": "goods wares merchandise stock",
    "boss": "charge boss leader lead leads",
    "money": "money gold coin coins pay payment price prices",
    "sea": "ship ships boat boats vessel",
    "spouse": "wife husband spouse",
    "dark": "dark unlit out",
    "power": "power powers powerful control controls rule rules influence",
    "mount": "mount mountain mountains peak summit",
}
_CANON = {w: c for c, ws in _CONCEPTS.items() for w in ws.split()}
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100, "dozen": 12}
_PERSON_NOUNS = set("""father mother grandmother grandfather wife husband son daughter brother sister apprentice
mentor teacher knight dwarves dwarf elves priest captain elder healer smith merchant guild king queen lord lady
governor keeper crew figure stranger""".split())
_SECRET = re.compile(r"\b(secretly|told no one|to himself|to herself|hides|hidden|in secret|nobody knows|no one knows)\b", re.I)
_NEG = re.compile(r"\b(no|not|never|none|nothing|nobody|without|isn'?t|aren'?t|wasn'?t|hasn'?t|haven'?t|doesn'?t|don'?t|didn'?t|free)\b", re.I)


_IRREG = {"saw": "see", "seen": "see", "found": "find", "heard": "hear", "knew": "know", "known": "know",
          "lost": "lose", "fought": "fight", "bought": "buy", "made": "make", "took": "take", "gave": "give",
          "came": "come", "went": "go", "left": "leave", "kept": "keep", "built": "build", "wrote": "write",
          "stole": "steal", "met": "meet", "ran": "run", "told": "tell", "sold": "sell", "brought": "bring",
          "thought": "think", "caught": "catch", "held": "hold", "spoke": "speak", "struck": "strike"}


def stem(w: str) -> str:
    w = w.lower().strip("'")
    if w in _CANON:
        return _CANON[w]
    if w in _IRREG:
        return _IRREG[w]
    for suf in ("ings", "ing", "ers", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if w in _CANON:
        return _CANON[w]
    if len(w) > 4 and w.endswith("e"):  # investigate / investigating -> investigat
        w = w[:-1]
    return w


def content(text: str) -> set[str]:
    """Content words, stemmed; number words are left out (numbers() compares those)."""
    return {stem(w) for w in re.findall(r"[A-Za-z']+", text)
            if w.lower() not in _STOP and w.lower() not in _NUMWORDS and len(w) > 1}


def numbers(text: str) -> set[int]:
    out = {int(n) for n in re.findall(r"\b\d+\b", text)}
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in _NUMWORDS:
            out.add(_NUMWORDS[w])
    if re.search(r"\blast year\b", text.lower()):
        out.add(1)
    return out


@dataclass
class Fact:
    text: str          # as written in the profile
    spoken: str        # as the NPC says it
    kind: str          # world | personal | gated | event | quest | role
    secret: bool = False
    words: frozenset = frozenset()


class FactStore:
    def __init__(self, profile: dict, *, trust: int, trusted_at: int, unlocked: Iterable[str] = (),
                 quest_status: Optional[dict] = None, events: Iterable[str] = (), role_knowledge: Iterable[str] = (),
                 known_terms: Iterable[str] = ()):
        ident = profile.get("identity", {})
        self.name = ident.get("name", "")
        self.role = ident.get("role", "")
        self.trust = trust
        self.trusted_at = trusted_at
        quest_status = quest_status or {}
        unlocked = set(unlocked)
        self.facts: list[Fact] = []
        add = self._add
        for t in profile.get("world_facts") or []:
            add(t, "world")
        for t in profile.get("dynamic_world_facts") or []:
            add(t, "world")
        for t in profile.get("personal_knowledge") or []:
            add(t, "personal", secret=bool(_SECRET.search(t)))
        for t in profile.get("dynamic_personal_knowledge") or []:
            add(t, "personal")
        gates = ((profile.get("capabilities") or {}).get("knowledge_gate") or {}).get("gated_facts") or []
        self.locked: list[str] = []
        for g in gates:
            if g.get("id") in unlocked or self._gate_ok(g.get("requires") or {}, quest_status):
                add(g["fact"], "gated")
            else:
                self.locked.append(g["fact"])
        for e in events:
            add(e, "event")
        for q in profile.get("active_quests") or []:
            if quest_status.get(q.get("id"), q.get("status", "available")) != "completed":
                add(q.get("description", ""), "quest")
        for t in role_knowledge:
            self.facts.append(Fact(t, t, "role", words=frozenset(content(t))))
        self.known = {k.lower() for k in known_terms} | {w.lower() for f in self.facts for w in re.findall(r"[A-Z][a-z']+", f.text)}
        self.known |= {p.lower() for p in self.name.split()}

    def _add(self, text: str, kind: str, secret: bool = False) -> None:
        if not text:
            return
        spoken = first_person(text, self.name, self.role) if kind not in ("event",) else text.rstrip(".") + "."
        self.facts.append(Fact(text, spoken, kind, secret, frozenset(content(text))))

    def _gate_ok(self, req: dict, quest_status: dict) -> bool:
        if "trust" in req and self.trust < int(req["trust"]):
            return False
        for key in ("quest_active", "quest"):
            if key in req:
                st = quest_status.get(req[key])
                if st not in ("active", "completed"):
                    return False
        return True

    def speakable(self, f: Fact) -> bool:
        return not f.secret or self.trust >= self.trusted_at

    def unknown_names(self, text: str) -> list[str]:
        """Capitalised words in the player's line that nothing in this world mentions."""
        out = []
        words = re.findall(r"[A-Za-z][\w']*", text)
        for i, w in enumerate(words):
            if not w[0].isupper() or w in ("I",):
                continue
            low = w.lower()
            if i == 0:  # sentence-initial capitals say nothing (as postgen's proper-noun pass)
                continue
            if low in _STOP or low in self.known or stem(low) in self.known:
                continue
            out.append(w)
        return out

    def ranked(self, query: str, *, kinds: Optional[set] = None, prefer_hidden: bool = False) -> list[tuple[Fact, float]]:
        """Facts covering the query's specific words, best first, each with its coverage (the share
        of those words it holds -- the number thresholds are applied to)."""
        specific = {w for w in content(query) if w not in _GENERIC}
        if not specific:
            return []
        order = {"gated": 0, "event": 1, "personal": 2, "world": 3, "quest": 4, "role": 5}
        scored = []
        for i, f in enumerate(self.facts):
            if kinds and f.kind not in kinds:
                continue
            hit = specific & f.words
            if not hit:
                continue
            coverage = len(hit) / len(specific)
            rank = coverage
            if prefer_hidden and f.kind == "gated":
                rank += 0.25
            # A fact ABOUT the topic (it opens on it: "The Border War was fought...") beats one that
            # mentions it ("I fought in the Border War...").
            lead = content(" ".join(re.findall(r"[A-Za-z']+", f.text)[:3]))
            if lead & hit:
                rank += 0.05
            rank -= order[f.kind] * 0.01 + i * 0.0001  # ties: the more particular kind, then profile order
            scored.append((rank, f, coverage))
        scored.sort(key=lambda x: -x[0])
        return [(f, c) for _, f, c in scored]

    def best(self, query: str, **kw) -> tuple[Optional[Fact], float]:
        r = self.ranked(query, **kw)
        return r[0] if r else (None, 0.0)

    def locked_match(self, query: str) -> bool:
        """Does the query touch a fact the NPC is keeping back (a gate not yet open)?"""
        specific = {w for w in content(query) if w not in _GENERIC}
        return any(specific & content(t) for t in self.locked)


# ── Does a fact hold the kind of answer asked for? ─────────────────────────────────────────────

def answer_type(question: str) -> str:
    q = question.lower().strip()
    m = re.match(r"^which (\w+)", q)
    if m:
        return "which:" + stem(m.group(1))
    if re.match(r"^(how many|how much)\b", q):
        return "number"
    if re.match(r"^how long\b", q):
        return "duration"
    if re.match(r"^when\b", q):
        return "time"
    if re.match(r"^where\b", q):
        return "place"
    if re.match(r"^(who|whom)\b", q):
        return "person"
    if re.match(r"^why\b", q):
        return "cause"
    if re.search(r"\b(name of|called|what'?s .* name)\b", q):
        return "name"
    if re.match(r"^(do|does|did|is|are|was|were|can|could|have|has|will)\b", q):
        return "yesno"
    return "any"


def holds(fact: Fact, kind: str, question: str) -> bool:
    t = fact.text
    asked = {w.lower().removesuffix("'s") for w in re.findall(r"[A-Z][a-z']+", question)}
    # names: capitalised words other than the sentence-initial one and ones the question used
    names = [w for i, w in enumerate(re.findall(r"[A-Za-z']+", t))
             if i > 0 and w[0].isupper() and w != "I" and w.lower().removesuffix("'s") not in asked]
    if kind.startswith("which:"):
        return kind.split(":", 1)[1] in fact.words
    if kind == "number":
        return bool(numbers(t))
    if kind == "duration":
        return bool(re.search(r"\bsince \w+", t, re.I)) or \
            (bool(numbers(t)) and bool(re.search(r"\b(years?|months?|weeks?|days?|nights?|decades?)\b", t, re.I)))
    if kind == "time":
        return bool(numbers(t)) or bool(re.search(r"\b(ago|last|since|when|during|decades?|years?)\b", t, re.I))
    if kind == "place":
        return bool(re.search(r"\b(in|at|on|near|from|beneath|under|behind|beyond|north|south|east|west|side|end)\b", t, re.I)) \
            and (bool(names) or bool(re.search(r"\b(north|south|east|west|forest|gate|dock|cliff|edge|side|end|cellar|well)\b", t, re.I)))
    if kind == "person":
        return bool(names) or any(w in _PERSON_NOUNS for w in re.findall(r"[a-z]+", t.lower()))
    if kind == "name":
        return bool(names)
    if kind == "cause":
        return bool(re.search(r"\b(because|since|after|so that|due to|caused)\b", t, re.I))
    return True


def consistent(claim: str, fact: Fact) -> bool:
    """Does `fact` agree with the player's claim? Disagrees on a negation flip, a different number,
    or a specific word the claim adds that the fact doesn't have."""
    if bool(_NEG.search(claim)) != bool(_NEG.search(fact.text)):
        return False
    cn, fn = numbers(claim), numbers(fact.text)
    if cn and fn and not (cn & fn):
        return False
    extra = {w for w in content(claim) if w not in _GENERIC} - fact.words
    return not extra
