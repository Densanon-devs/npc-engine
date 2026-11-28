"""Turn profile facts, written about an NPC, into what the NPC says about itself.

Profiles describe the NPC from outside: "Fought in the Border War as a young man", "Bess overheard
the guild...", "Her late husband built the inn". Spoken, those become "I fought...", "I overheard...",
"My late husband...". This is the one place that conversion lives.

It is deliberately conservative: when a sentence doesn't match a shape it knows, it is left as it
is (a third-person fact about someone else is already fine to say).
"""
from __future__ import annotations

import re

# Third-person present verbs that start an implicit-subject fact or follow a coordinator.
# Past forms need no change; these need -s dropped (or an irregular form).
_IRREGULAR = {"has": "have", "is": "am", "does": "do", "was": "was", "goes": "go"}
_VERB_S = set("""
believes buys carries commands cares controls dreams drinks fears feeds hears helps hides hopes imports
keeps knows lives loves misses owns plans protects repairs runs sells sends serves steals suspects
tends thinks trades trusts uses wants watches wishes works distrusts tolerates leads guards
needs offers asks seeks owes pays gives brings searches
""".split())
_PAST = set("""
fought lost saw found learned built forged overheard inherited trained grew came heard made took
left knew kept wrote stole met raised taught was had did
""".split())
_ADVERBS = {"secretly", "genuinely", "still", "often", "always", "never", "quietly", "once", "really"}
_MODALS = {"can", "will", "could", "would", "must", "should"}
_KIN = r"(wife|husband|son|daughter|father|mother|apprentice|brother|sister|ship|grandmother|grandfather|crew|friend|mentor)"


def _base(verb: str) -> str:
    v = verb.lower()
    if v in _IRREGULAR:
        return _IRREGULAR[v]
    if v.endswith("ies"):
        return v[:-3] + "y"
    if re.search(r"(ches|shes|sses|xes|zes)$", v):
        return v[:-2]
    if v.endswith("s"):
        return v[:-1]
    return v


def _is_verb(word: str) -> bool:
    w = word.lower()
    return w in _VERB_S or w in _IRREGULAR or w in _PAST or w in _MODALS or (len(w) > 4 and w.endswith("ed"))


def _subject_verb(rest: str) -> str:
    """'distrusts the guild but keeps it to himself' -> 'distrust the guild but keep it to myself'
    (the text after an 'I' subject)."""
    words = rest.split(" ")
    if not words:
        return rest
    i = 0
    if words[0].lower() in _ADVERBS and len(words) > 1:
        words[0] = words[0].lower()
        i = 1
    if words[i].lower() in _VERB_S or words[i].lower() in _IRREGULAR:
        words[i] = _base(words[i])
    else:
        words[i] = words[i].lower()
    out = " ".join(words)
    # Coordinated verbs keep the same subject: ", carries", " but keeps", " and tends".
    out = re.sub(r"((?:,| but| and)\s+)([a-z]+s)\b",
                 lambda m: m.group(1) + (_base(m.group(2)) if m.group(2) in _VERB_S else m.group(2)), out)
    return re.sub(r"\b(himself|herself)\b", "myself", out)


def name_forms(name: str) -> list[str]:
    """The ways a fact may name the NPC: the full name, then its distinctive single word
    ('Captain Reva' -> Reva; 'Old Bones' stays whole)."""
    forms = [name]
    parts = name.split()
    titles = {"captain", "guard", "old", "the", "sir", "lady", "lord", "brother", "sister", "master"}
    if len(parts) > 1:
        tail = [p for p in parts if p.lower() not in titles]
        if len(tail) == 1 and tail[0] != name:
            forms.append(tail[0])
    return forms


def first_person(fact: str, name: str, role: str = "") -> str:
    """One fact, spoken by the NPC it describes."""
    s = fact.strip().replace(" -- ", ", ").replace("--", ", ")
    if not s:
        return s
    forms = name_forms(name)
    alt = "|".join(re.escape(f) for f in forms)
    self_ref = False  # the sentence is (now) about the NPC, so its he/she/his/her are "I"/"my"

    # "Bess overheard...", "Noah believes...", "Pip found..." -> "I ..."
    m = re.match(rf"^(?:{alt})\s+(.*)$", s)
    lead = m.group(1).split(" ")[0].strip(",") if m else ""
    if m and (_is_verb(lead) or lead.lower() in _ADVERBS):
        s = "I " + _subject_verb(m.group(1))
        self_ref = True
    # "Her late husband built..." / "His forge..." -> "My ..."
    elif re.match(r"^(Her|His)\b", s):
        s = re.sub(r"^(Her|His)\b", "My", s)
        self_ref = True
    # Implicit subject: "Fought in...", "Secretly inflates...", "Has served...", "Trained by..."
    else:
        first = s.split(" ")[0].strip(",")
        second = s.split(" ")[1] if " " in s else ""
        if first.lower() in _PAST and second == "by":  # passive: "Trained by a knight"
            s = "I was " + s[0].lower() + s[1:]
            self_ref = True
        elif _is_verb(first) or (first.lower() in _ADVERBS and _is_verb(second)):
            s = "I " + _subject_verb(s)
            self_ref = True
        # "The village healer, trained in..." -- a bare noun phrase naming the NPC's own role
        elif role and re.match(r"^(The|A|An)\s", s) and _is_role_phrase(s.split(",")[0], role):
            s = "I'm " + s[0].lower() + s[1:]

    # The NPC named mid-sentence. As the subject of a verb: "Three nights ago Finn saw" -> "I saw";
    # possessive: "Bess's husband" -> "my husband"; otherwise an object: "owes Old Bones" -> "owes me".
    s = re.sub(rf"\b(?:{alt})'s\b", "my", s)
    def _named(mm):
        verb = mm.group(1)
        return "I " + (_base(verb) if verb in _VERB_S or verb in _IRREGULAR else verb)
    s2 = re.sub(rf"(?<=\w\s)(?:{alt})\s+([a-z]+)\b(?=)", lambda mm: _named(mm) if _is_verb(mm.group(1)) else mm.group(0), s)
    s2 = re.sub(rf"(?<=\w\s)(?:{alt})\b", "me", s2)
    if s2 != s:
        self_ref = True
        s = s2

    if self_ref:
        s = re.sub(rf"\b(lost|left|married|buried|raised|trained|found)\s+{_KIN}\b", r"\1 my \2", s)
        s = _own_pronouns(s)
    s = re.sub(r"\b(was|is) (his|her) (grandmother|grandfather|mother|father|teacher|mentor)\b", r"\1 my \3", s)
    s = re.sub(r"\b(appointed|made|named|hired|chose) (him|her)\b", r"\1 me", s)
    s = s[0].upper() + s[1:]
    if not re.search(r"[.!?]$", s):
        s += "."
    return s


def first_person_text(text: str, name: str, role: str = "") -> str:
    """A passage (a quest description): each sentence converted; a sentence opening on 'He'/'She'
    right after one about the NPC refers to the NPC too."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out, prev_self, prev_other = [], False, False
    for sent in sentences:
        if prev_self and re.match(r"^(He|She)\s", sent):
            sent = re.sub(r"^(He|She)\s+(\w+)", lambda m: "I " + (_base(m.group(2)) if m.group(2) in _VERB_S or m.group(2) in _IRREGULAR else m.group(2)), sent)
            out.append(sent)
            continue
        spoken = first_person(sent, name, role)
        if prev_self and not prev_other and spoken == first_person(sent, "\x00", role):
            spoken = _own_pronouns(spoken)  # untouched, after one about the NPC: "Help him understand" -> "Help me"
        prev_self = spoken.startswith(("I ", "My ", "I'm "))
        prev_other = _names_other(sent, name)  # "...apprentice Tam vanished. Find any trace of him": him is Tam
        out.append(spoken)
    return " ".join(out)


# Capitalised words that open a sentence without naming anyone.
_SENTENCE_OPENERS = {"i", "my", "the", "a", "an", "there", "this", "that", "it", "every", "some", "one",
                     "two", "three", "four", "five", "ships", "smugglers", "someone", "something"}
# Imperatives that open a quest objective ("Meet Elara at her hut"): a verb, not a person.
_IMPERATIVES = {"ask", "bring", "climb", "compare", "descend", "do", "eliminate", "enter", "examine", "explore",
                "find", "gather", "listen", "meet", "patrol", "receive", "recover", "report", "restore",
                "return", "search", "sit", "speak", "talk", "tell", "track", "take", "go", "help", "give",
                "deliver", "escort", "protect", "guard", "clear", "defeat", "investigate", "retrieve", "visit"}
_NOT_PERSON_BEFORE = {"the", "of", "a", "an", "in", "from", "to", "at", "on", "near", "past", "across", "beyond"}


def _names_other(sentence: str, name: str) -> bool:
    """Does the sentence name a person other than the NPC: a capitalised word mid-sentence that isn't
    a place after 'the'/'of'/'in'... or part of a run of capitals?"""
    forms = {f.lower() for f in name_forms(name)}
    words = sentence.split(" ")
    for i in range(1, len(words)):
        bare = re.sub(r"[^\w]", "", words[i])
        prev = re.sub(r"[^\w]", "", words[i - 1])
        if bare and bare[0].isupper() and bare not in ("I", "My") and bare.lower() not in forms \
                and re.sub(r"s$", "", bare.lower()) not in forms \
                and prev.lower() not in _NOT_PERSON_BEFORE and not (prev and prev[0].isupper()):
            return True
    return False


def _own_pronouns(s: str) -> str:
    """In a sentence about the NPC, its he/she/him/his/her are the NPC's own -- until another
    person is named. A capitalised word counts as a person unless it follows 'the'/'of'/'in'...
    (a place: 'the Border War', 'of Meridia') or opens a run of capitals ('Iron Ridge')."""
    words = s.split(" ")
    out, other = [], False
    for i, w in enumerate(words):
        bare = re.sub(r"[^\w]", "", w)
        if i == 0 and bare and bare[0].isupper() and bare.lower() not in _SENTENCE_OPENERS                 and bare.lower() not in _IMPERATIVES:
            other = True  # "Elena did not die... she was poisoned": she is Elena
        elif i > 0 and bare and bare[0].isupper() and bare not in ("I", "My"):
            prev = re.sub(r"[^\w]", "", words[i - 1]).lower()
            prev_cap = bool(re.match(r"[A-Z]", re.sub(r"[^\w]", "", words[i - 1]) or "x"))
            if prev not in _NOT_PERSON_BEFORE and not prev_cap:
                other = True
        low = bare.lower()
        if not other and low in ("his", "her", "him", "he", "she"):
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if low in ("he", "she"):
                rep = "I"
                if nxt in _IRREGULAR or (nxt.endswith("s") and not nxt.endswith("ss")):
                    words[i + 1] = _base(nxt)
            elif low == "him" or (low == "her" and (not nxt or not re.match(r"[a-z]", nxt) or nxt in ("of", "to", "and", "a"))):
                rep = "me"
            else:
                rep = "my"
            w = w.replace(bare, rep)
        out.append(w)
    return " ".join(out)


def _is_role_phrase(phrase: str, role: str) -> bool:
    """'The village healer' for a 'Village Healer': short, verbless, and shares the role's words."""
    words = re.findall(r"[a-z]+", phrase.lower())
    if len(words) > 5 or any(_is_verb(w) or w in ("are", "were") for w in words):
        return False
    wb = {w for w in re.findall(r"[a-z]+", role.lower()) if len(w) > 3}
    return bool(set(words) & wb)


def lower_first(s: str) -> str:
    """For 'Well, <fact>': lower-case the first letter unless it starts a name or 'I'."""
    if not s or s.startswith(("I ", "I'm ", "I'")):
        return s
    first = s.split(" ")[0]
    if first in ("The", "A", "An", "My", "There", "It", "This", "That", "Every", "Three", "Ships", "Smugglers"):
        return s[0].lower() + s[1:]
    return s
