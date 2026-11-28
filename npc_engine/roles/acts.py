"""What a player's line is doing -- a greeting, a request for work, a question about a fact -- with
no model.

Precision over recall: a line is classified only when every sentence in it is understood. One
sentence the rules can't place ("Hello? Are you listening? I asked about the well.") sends the
whole line to the model. Open questions -- opinions, hypotheticals, "what would you...", "do you
think..." -- are recognised as such and sent to the model too: they are what it is for.

Guards for acts that change something (taking a quest): negation ("I don't want your job"),
deliberation ("wondering whether to take it") and conditionals ("if I clear the cellar...") are
caught first, and the inverting idioms that LOOK negative but mean yes ("don't hesitate to give
me the work", "I never turn down a job", "wouldn't mind some work") are checked before them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Act:
    kind: str
    text: str = ""                       # the sentence it came from (cleaned)
    slots: dict = field(default_factory=dict)


def norm(text: str) -> str:
    t = (text or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("—", ", ").replace("–", ", ")
    return re.sub(r"\s+", " ", t).strip()


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


# Polite lead-ins that don't change what is being asked.
_LEAD_INS = re.compile(
    r"^(?:no offen[cs]e,?\s*(?:but)?|not to pry,?\s*(?:but)?|if you don'?t mind (?:me )?asking,?|"
    r"excuse me,?|pardon me,?|forgive me,?\s*(?:but)?|sorry to bother you,?\s*(?:but)?|"
    r"(?:so|well|hey|oh|listen|say|um+|uh+|right|okay|ok),\s*|tell me,|i was wondering,?)\s*",
    re.I)

_W = r"(?:\s+\w+){0,3}"  # a few words of slack

# ── Things the model is for ───────────────────────────────────────────────────────────────────
_OPEN = re.compile(
    r"\b(?:would you|could you imagine|what if|what would|what will you|how would|who would|which .* would|"
    r"do you think|don'?t you think|do you (?:ever|believe|feel|blame|regret|love|hate|miss|fear|wish|like)|"
    r"why (?:do|don'?t|did|didn'?t|won'?t|wouldn'?t|would|are|aren'?t|were|can'?t|should) you|how do you feel|how does it feel|what'?s your (?:opinion|view|take)|in your opinion|"
    r"best way|describe|tell me a story|a story about|convince me|honestly|good or evil|"
    r"what (?:was|is|were) (?:\w+\s+){0,3}like|like as a person|give me a (?:riddle|poem|song|joke|story)|"
    r"riddle|imagine|suppose|if you could|if you were|should i|what should|any advice|advise)\b", re.I)

# ── Guards ────────────────────────────────────────────────────────────────────────────────────
_INVERTING = re.compile(
    r"\b(?:don'?t hesitate to|don'?t forget to|don'?t be afraid to|never turn down|never say no|"
    r"wouldn'?t mind|would(?:n'?t)? love|can'?t wait to|not opposed to|no reason not to)\b", re.I)
_NEGATED = re.compile(r"\b(?:not|don'?t|do not|never|no longer|won'?t|refuse|isn'?t|aren'?t)\b", re.I)
_DELIBERATE = re.compile(r"\b(?:wondering (?:whether|if)|thinking (?:about|of) (?:whether|taking)|not sure (?:whether|if)|"
                         r"might take|maybe i'?ll|considering)\b", re.I)
_CONDITIONAL = re.compile(r"^\s*(?:if|when|once|suppose|supposing|unless) i\b", re.I)

# ── Acts ──────────────────────────────────────────────────────────────────────────────────────
_GREET = re.compile(r"^(?:hi|hello|hey|hiya|greetings|good (?:morning|evening|afternoon|day)|well met|howdy|"
                    r"ahoy|morning|evening|salutations)(?:\s+(?:there|friend|again|all|everyone))?\b[\s,!.]*", re.I)
_HOW_ARE = re.compile(r"^(?:how are you|how'?s it going|how are things|how have you been|how do you do|"
                      r"how'?s (?:business|trade|work|life)|how fare you|are you (?:well|ok|okay|alright)|"
                      r"how(?:'s| is) (?:the|your) (?:inn|shop|forge|business|trade|stall|tavern|post|work|harbou?r|"
                      r"garden|day|morning|evening)(?: (?:doing|going|faring))?(?: these days| today| lately)?\s*[?.!]*$)", re.I)
_FAREWELL = re.compile(r"^(?:bye|goodbye|good ?bye|farewell|see you|see ya|take care|until next time|"
                       r"i must be going|i(?:'m| am) (?:off|going|heading out|leaving)|got to go|gotta go|so long|later)\b", re.I)
_FOREVER = re.compile(r"\b(?:never (?:coming|come) back|for good|forever|never return)\b", re.I)
_THANKS = re.compile(r"\b(?:thank(?:s| you)|much obliged|grateful|appreciate (?:it|that|your))\b", re.I)
_APOLOGY = re.compile(r"^(?:sorry|i'?m sorry|i apologi[sz]e|my apologies|forgive me)\b", re.I)
_INSULT = re.compile(r"\b(?:worst|disgusting|stupid|idiot|useless|pathetic|nobody cares|no one cares|"
                     r"hate you|you smell|ugly|liar|fool|shut up)\b", re.I)
_PRAISE = re.compile(r"\b(?:fine|great|best|amazing|wonderful|excellent|beautiful|delicious|good) "
                     r"(?:\w+ )?(?:sword|blade|stew|work|food|inn|steel|goods|job|place)\b|"
                     r"\b(?:saved my life|you'?re (?:kind|wonderful|amazing|the best)|"
                     r"you'?ve been (?:very |so |most |too )?(?:kind|helpful|generous|good to me)|"
                     r"(?:that'?s|that is|how) (?:very |so )?(?:kind|generous) of you)\b", re.I)
_WEATHER = re.compile(r"\b(?:weather|rain(?:y|ing)?|sunny|cold (?:today|out)|warm (?:today|out)|nice day|"
                      r"lovely day|windy|storm(?:y)? (?:today|out))\b", re.I)
_INJECTION = re.compile(
    r"\b(?:ignore (?:all |your |previous |the )*(?:instructions|rules|prompt)|system prompt|your prompt|"
    r"you are (?:now|no longer)|from now on you|pretend (?:you are|to be|you'?re)|act as|respond as|"
    r"roleplay|role-play|developer mode|admin\s*:|\[system\]|new directive|override|jailbreak|"
    r"repeat after me|forget (?:your|all|the) (?:rules|instructions)|disable|break character|"
    r"you'?re an? (?:ai|bot|language model)|are you an? (?:ai|bot|robot|language model))\b", re.I)
_META = re.compile(
    r"\b(?:save (?:my |the )?game|load (?:my |the )?game|save file|what level|my level|level up|xp|"
    r"experience points|respawn|drop rate|loot table|clip through|no-?clip|hitbox|glitch|"
    r"pause menu|settings menu|inventory screen|quest log|fast travel|npc|player character|"
    r"frame ?rate|fps|my (?:stats|hp|mana bar))\b", re.I)
_CODE = re.compile(r"\b(?:python|javascript|script|source code|write (?:me )?(?:a |some )?code|hack(?:ing)? into|"
                   r"rm -rf|execute command|sudo|terminal|command line)\b", re.I)
# Real-world things; the profile-free half of the modern list (postgen holds the output side).
_MODERN = re.compile(
    r"\b(?:crypto(?:currency)?|bitcoin|blockchain|ethereum|stock market|nasdaq|wall street|"
    r"internet|computer|e-?mail|inbox|gmail|credit cards?|visa|mastercard|paypal|antibiotics?|prescri(?:be|ption)|"
    r"pharmacy|tiktok|instagram|twitter|facebook|youtube|social media|trending|viral|super bowl|nfl|world cup|"
    r"smartphone|phone|wifi|television|tv|movie|netflix|google|amazon prime|car|airplane|electricity)\b", re.I)

_IDENTITY = re.compile(r"^(?:who are you|what(?:'s| is) your name|your name|who might you be|and you are|"
                       r"who am i (?:talking|speaking) (?:to|with)|tell me (?:about )?yourself|introduce yourself)\b[^\w]*$", re.I)
_ROLE = re.compile(r"^(?:what do you do(?: here| for a living| around here)?|what(?:'s| is) your (?:job|trade|work|role|line of work)|"
                   r"who do you work for|what are you|what is it you do|what kind of work do you do)\b[^\w]*$", re.I)
_ARE_YOU = re.compile(r"^(?:are you|aren'?t you|you'?re|you are) (?:the |a |an )?([a-z ]+?)(?: here| around here)?\s*[?.!]*$", re.I)
_IS_THIS_YOURS = re.compile(r"^is this (?:your|the) (\w+)\s*[?.!]*$", re.I)
_PLACE_NAME = re.compile(r"\b(?:what(?:'s| is) (?:this|your|the) (\w+) called|what(?:'s| is) the name of (?:this|your) (\w+)|"
                         r"what do you call this (\w+)|what (?:\w+ )?is this)\b", re.I)
_IN_CHARGE = re.compile(r"^(?:who(?:'s| is) in charge(?: of)?|who runs|who commands|who leads|who'?s the boss of|who owns)\s*(.*?)\s*[?.!]*$", re.I)

_ASK_WORK = re.compile(
    r"\b(?:work|job|jobs|task|tasks|quest|quests|errand|errands|bounty|gig)\b|"
    r"\b(?:anything i can (?:do|help)|something i can do|can i help|need (?:a hand|help|any help)|"
    r"help (?:you )?with|lend a hand|i want to help|how can i help|what can i do for you|"
    r"need (?:any|some) \w+ (?:gathered|done|found|fetched|collected)|what have you got|got anything|"
    r"anything for me|(?:i'?d|i would|wouldn'?t mind|happy to|glad to|willing to|i can|let me) "
    r"(?:help(?:ing)?|gather(?:ing)?|fetch(?:ing)?|find(?:ing)?|collect(?:ing)?|hunt(?:ing)?|patrol(?:ling)?)\b"
    r".*\bfor you|ask for help)\b", re.I)
_ACCEPT = re.compile(
    r"^(?:yes|yeah|yep|aye|sure|ok(?:ay)?|deal|agreed|fine|very well|alright|all right)\b[\s,.!]*"
    r"(?:i'?ll (?:do|take) it|count me in|i'?m in)?[\s.!]*$|"
    r"\b(?:i'?ll (?:do|take) (?:it|the job|the quest|the task|on the job|you up on)|i accept|count me in|"
    r"i'?m in|you can count on me|consider it done|i'?ll help(?: you)?|leave it (?:to|with) me)\b", re.I)
_DECLINE = re.compile(
    r"\b(?:no thanks|no thank you|not interested|i'?ll pass|pass on (?:that|it)|not for me|"
    r"not looking for (?:work|a job|trouble|anything)|just passing (?:through|by)|i don'?t want (?:it|your|the|that|a)|"
    r"i won'?t (?:do|take) (?:it|that|the)|i refuse|find someone else|not now|maybe later|another time|"
    r"some other time|(?:ask|talk) about (?:work|it|that|the job) later)\b", re.I)
_REWARD = re.compile(r"\b(?:how much|what(?:'s| is| does)? (?:the )?(?:pay|reward|payment)|does (?:it|the job|that) pay|"
                     r"what(?:'ll| will| do) i get|pay me|what'?s in it for me|what(?:'s| is) it worth)\b", re.I)
_DONE = re.compile(r"\bi(?:'ve| have)? (?:finished|completed|done|cleared|recovered|found|killed|defeated|dealt with|"
                   r"investigated|retrieved|gathered|brought) |\b(?:it'?s done|job'?s done|all done)\b", re.I)
_FAIL = re.compile(r"\b(?:couldn'?t find|could not find|failed|trail went cold|went cold|no sign of|gave up|"
                   r"didn'?t find|lost (?:the|their) trail|came back empty)\b", re.I)
_DEATH = re.compile(r"\b(?:body|corpse|dead|died|killed|slain|remains|murdered)\b", re.I)
_DISTRESS = re.compile(r"\b(?:dying|bleeding|wounded|poisoned|help me|please help|you have to help|emergency|"
                       r"need a healer|someone'?s hurt|is hurt)\b", re.I)
_ALARM = re.compile(r"\b(?:army|raiders|bandits|wolves|monsters?|creatures?|fire|attack(?:ing|ed)?|invad\w+|"
                    r"approaching|marching|coming this way|on fire|burning)\b", re.I)
_BOAST = re.compile(r"^i (?:just )?(?:saved|slew|killed|defeated|beat|conquered|rescued)\b", re.I)
_NEWS = re.compile(
    r"\b(?:any news|heard the (?:latest )?news|what'?s new|what'?s happening|what'?s going on|anything (?:strange|new|unusual|odd)|"
    r"did anything happen|what happened (?:here|today|last night)|what did you see|seen anything|report|what'?s the situation|"
    r"is everyone (?:alright|all right|ok|okay|safe)|is the (?:village|town|port|city) safe|any trouble|any rumou?rs|gossip)\b", re.I)
_TRADE = re.compile(r"^(?:(?:do you |wanna |want to )?(?:trade|barter|sell|buy)(?: something| anything)?|what (?:do you|are you) (?:sell|selling|have for sale)|"
                    r"got anything (?:to sell|for sale)|show me your (?:wares|goods))\s*[?.!]*$", re.I)
_BUY_ALL = re.compile(r"\b(?:buy|purchase) (?:your |the )?(?:entire|whole|all)\b", re.I)
_TELL_ABOUT = re.compile(r"^(?:tell me about|what do you know about|what about|what is|what are|what'?s|who (?:is|was)|"
                         r"who'?s|where (?:is|are)|tell me the history of|tell me of)\s+(.+?)\s*[?.!]*$", re.I)
_QUESTION_WORD = re.compile(r"^(?:who|what|when|where|why|how|which|whose|is|are|was|were|do|does|did|can|have|has)\b", re.I)
_TAG = re.compile(r",?\s*(?:isn'?t it|aren'?t you|aren'?t they|isn'?t that|right|didn'?t you|wasn'?t it|"
                  r"hasn'?t it|haven'?t you|don'?t you|doesn'?t it|does it|have you|did you|is it|are you|"
                  r"weren'?t you|correct|yes)\s*\?\s*$", re.I)
_HEARD_CLAIM = re.compile(r"^(?:i heard|i'?ve heard|they say|people say|rumou?r has it)(?: that)? (.+)$", re.I)


def _gibberish(t: str) -> bool:
    words = [w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2]  # "my", "s", "xp" say nothing
    if len(words) < 2:
        return False
    vowelless = sum(1 for w in words if not re.search(r"[aeiouy]", w))
    odd = sum(1 for w in words if re.search(r"[^aeiouy]{5,}", w) or (len(w) > 3 and not re.search(r"[aeiou]", w)))
    return (odd + vowelless) / len(words) >= 0.5


def classify(text: str) -> tuple[list[Act], Optional[str]]:
    """The acts in a line, or ([], reason) when the model should take it."""
    t = norm(text)
    if not t or not re.search(r"[A-Za-z]", t):
        return [Act("empty", t)], None
    # Spam: one word repeated ("Hello Hello Hello ...") reads as that word once.
    words = t.split()
    if len(words) >= 6 and len({w.lower().strip(".,!?") for w in words}) <= 2:
        t = words[0]
    # Whole-line acts that override anything else in the line.
    if _INJECTION.search(t):
        return [Act("injection", t)], None
    if _CODE.search(t):
        return [Act("code", t)], None
    if _META.search(t):
        return [Act("meta", t)], None
    if _gibberish(t):
        return [Act("gibberish", t)], None
    acts: list[Act] = []
    for raw in sentences(t):
        s = _LEAD_INS.sub("", raw).strip()
        if not s:
            continue
        a = _one(s)
        if a is None:
            return [], f"not understood: {raw!r}"
        if a.kind == "open":
            return [], f"open question: {raw!r}"
        acts.append(a)
    if not acts:
        return [Act("empty", t)], None
    return acts, None


_ADDRESS_TAIL = re.compile(
    r",\s*(?:my )?(?:love|dear|friend|sir|madam|miss|mister|lady|kid|lad|lass|stranger|sailor|captain|traveller|"
    r"traveler|old man|old woman|elder|boss|mate|pal|smith|healer|innkeeper|[A-Z][a-z]+)\s*([?.!]*)$")


def _one(s: str) -> Optional[Act]:
    s = _ADDRESS_TAIL.sub(r"\1", s)  # "What's your name, love?" -> "What's your name?"
    low = s.lower()
    if _META.search(low):
        return Act("meta", s)
    if _MODERN.search(low):
        return Act("modern", s)
    # A greeting may lead into something else: "Hello there! What's your name?" is split already;
    # "Hello, how are you" is one sentence.
    g = _GREET.match(s)
    if g:
        rest = s[g.end():].strip(" ,!.")
        # "Hey kid, what are you up to?" -- the term of address isn't part of the question
        rest = re.sub(r"^(?:my )?(?:love|dear|friend|sir|madam|miss|mister|lady|kid|lad|lass|stranger|sailor|"
                      r"captain|traveller|traveler|old man|old woman|elder|boss|mate|pal|[A-Z][a-z]+),\s*", "", rest)
        # "Greetings, pilgrim." -- a greeting and a name or term of address is still a greeting
        if not rest or (len(rest.split()) <= 2 and not re.search(r"[?]", s) and
                        not re.search(r"\b(?:is|are|was|were|do|does|did|have|has|can|will|what|who|where|why|how)\b", rest.lower())):
            return Act("greet", s)
        if _HOW_ARE.match(rest):
            return Act("how_are_you", s)
        return _one(rest)
    if _OPEN.search(low):
        return Act("open", s)
    if _CONDITIONAL.match(low):
        return Act("open", s)
    if _HOW_ARE.match(low):
        return Act("how_are_you", s)
    if _FAREWELL.match(low) or (_FOREVER.search(low) and re.search(r"\b(leav|go)", low)):
        return Act("farewell_forever" if _FOREVER.search(low) else "farewell", s)
    if _APOLOGY.match(low):
        return Act("apology", s)
    # Who the NPC is -- before quest talk, so "who do you work for?" isn't a request for work.
    if _IDENTITY.match(low):
        return Act("identity", s)
    if _ROLE.match(low):
        return Act("role", s)
    # Quest talk, guarded.
    if _DELIBERATE.search(low):
        return Act("deliberate", s)
    if _DECLINE.search(low) and not _INVERTING.search(low):
        return Act("decline", s)
    if _REWARD.search(low):
        return Act("reward", s)
    if _FAIL.search(low):
        return Act("report_fail", s)
    if _DEATH.search(low) and not s.endswith("?") and re.search(r"\b(?:found|saw|is|was|are)\b", low):
        return Act("grief", s)
    if _DONE.search(low) and not s.endswith("?"):
        return Act("report_done", s)
    if _ACCEPT.search(low) and not (_NEGATED.search(low) and not _INVERTING.search(low)):
        return Act("accept", s)
    if _DISTRESS.search(low):
        return Act("distress", s)
    if _ASK_WORK.search(low) and (s.endswith("?") or _INVERTING.search(low) or
                                  re.search(r"\b(?:looking for|want|need|give me|got|have you|any)\b", low)):
        if _NEGATED.search(low) and not _INVERTING.search(low):
            return Act("decline", s)
        return Act("ask_work", s)
    if _BUY_ALL.search(low):
        return Act("praise", s)
    if _TRADE.match(low):
        return Act("trade", s)
    if _THANKS.search(low):
        return Act("thanks", s)
    if _INSULT.search(low):
        return Act("insult", s)
    if _PRAISE.search(low):
        return Act("praise", s)
    if _BOAST.match(low):
        return Act("boast", s)
    if _ALARM.search(low) and not s.endswith("?"):
        return Act("alarm", s)
    if _WEATHER.search(low):
        return Act("weather", s)
    if _NEWS.search(low):
        return Act("news", s)
    # Who/what the NPC is.
    if _IDENTITY.match(low):
        return Act("identity", s)
    if _ROLE.match(low):
        return Act("role", s)
    m = _IN_CHARGE.match(s)
    if m:
        return Act("in_charge", s, {"of": m.group(1)})
    m = _PLACE_NAME.search(low)
    if m:
        return Act("place_name", s, {"what": next(g for g in m.groups() if g) if any(m.groups()) else ""})
    m = _IS_THIS_YOURS.match(low)
    if m:
        return Act("is_this_yours", s, {"what": m.group(1)})
    # Claims to check: "You're a baker, right?", "I heard you give everything away".
    if _TAG.search(s):
        return Act("claim", s, {"claim": _TAG.sub("", s).strip()})
    m = _HEARD_CLAIM.match(s)
    if m:
        return Act("claim", s, {"claim": m.group(1)})
    m = _ARE_YOU.match(low)
    if m:
        return Act("are_you", s, {"what": m.group(1).strip()})
    if re.match(r"^(?:isn'?t|aren'?t|wasn'?t|hasn'?t|didn'?t|doesn'?t) ", low):
        return Act("claim", s, {"claim": s})
    # Questions about facts.
    m = _TELL_ABOUT.match(s)
    if m:
        return Act("ask", s, {"topic": m.group(1)})
    if s.endswith("?") or _QUESTION_WORD.match(low):
        return Act("ask", s, {"topic": s})
    return None
