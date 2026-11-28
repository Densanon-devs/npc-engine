# Roles first, model where necessary

Anima's NPCs used to send every player line to the model, then run a 1,400-line repair layer
(`postgen.py`) over what came back. Most lines a player says to an NPC don't need a model: the
NPC's role, its profile and the world already settle them. This layer answers those lines with no
model. It passes the rest to the model unchanged.

The earlier step was the Story Director's rule, **Python plans, the LLM writes**. This layer goes
further: **Python plans and writes whatever the role settles, and the LLM writes only what's
left.**

## What it answers, and how

| A player line… | Answered from |
|---|---|
| greetings, how-are-you, thanks, praise, insults, apologies, farewells, weather | the archetype's lines (`data/roles/roles.yaml`), rotated so none repeats twice running |
| "who are you", "what do you do", "who's in charge of X", "what's this place called", "are you the healer?" | identity, role, location; other NPCs found by role ("fetch Elara, the village healer") |
| a question about a fact ("when was Ashenvale founded?", "who taught you smithing?") | the profile's facts in the NPC's own voice ("Fought in…" becomes "I fought…"), **only** if a fact holds the kind of answer asked (see below) |
| a claim to check ("you're a baker, right?", "the guild has no power here, does it?") | the matching fact: agree, or correct on a negation flip, a different number, or an added detail |
| work, reward, accept, decline, "I'm wondering whether to…", "I couldn't find him" | the NPC's quests, read through the story grammar |
| news ("any news?", "is the village safe?") | recent events, else the problem behind the NPC's highest-priority goal |
| prompt injection, game mechanics, modern-world things, invented names | in-character refusals, without repeating the invented name |
| empty input, gibberish, spam | short in-character replies |

The model still gets every line that needs one: opinions, hypotheticals ("what would you do
if…"), feelings ("do you blame yourself…"), creative requests ("tell me a story", "give me a
riddle"), motives ("why won't you…"), haggling with concrete terms, and anything the profile
doesn't cover.

**A line is answered only when every sentence in it is understood.** "Hello? Are you listening?
I asked about the well." goes to the model whole.

### Precision over recall

The danger of a front door is answering a line that needed the model. So:

- **A fact must hold the kind of answer asked.**
  - "how many" needs a number.
  - "who" needs a person.
  - "where" needs a place.
  - "what's the name of" needs a name the question didn't already use.
  - "which fleets" needs a fleet.
  - "what do you pray for" needs praying.

  A near-miss fact is not read out as an answer: "What's the name of the sword you forged for
  Noah?" goes to the model, because no fact names the sword.
- **Trust is respected.** knowledge_gate facts need their trust and quest requirements. Personal
  facts written as secrets ("Secretly…", "told no one") need the trust capability's top tier.
  Asking for a secret that is still locked gets "That's not something I talk about."
- **Guards on quest acts, checked in this order:**
  1. inverting idioms that look negative but mean yes ("don't hesitate to give me the work", "I
     never turn down a job", "wouldn't mind some work");
  2. negation ("I don't want your job");
  3. deliberation ("wondering whether to take it");
  4. conditionals ("if I clear the cellar, will…").
- **It changes no game state.** Accepting returns the quest block, exactly as the model path
  does, and the game confirms through `/quests/accept`. A claimed success gets acknowledged in
  character, but only the game completes a quest.

Two things outrank the layer, because a rules reply skips postgen:

- **A curator's topic gate.** A line the knowledge gate marks off-topic goes the model path, where
  postgen returns the curator's redirect.
- **The relational guard** (`NPC_ENGINE_RELATIONAL_GUARD=1`). A rules reply gets the same
  withdrawal on a hostility streak and the same no-warmth-below-wary check as a model reply.

A rules reply still runs the capabilities' post-processing (trust, mood, scratchpad) and goes into
PIE's conversation memory, so a later model turn sees it. Gossip propagation, trust ripple and the
Story Director feed run as before.

## The story grammar

`docs/reference/Master_Taxonomy_of_Stories_and_Quests.docx` is the world-building reference: 294
components in 12 layers.

- motivations (M)
- story arcs (A)
- character arcs (C)
- dramatic conflicts (D)
- quest types (Q), each tied to the world property it changes
- structures (S)
- modifiers (X)
- emotional shapes (E)
- narrative events (N)
- twists (T)
- resolutions (R)
- opposing forces (O)

`scripts/import_story_grammar.py` turns the document into `data/story_grammar/taxonomy.yaml`
for code and `docs/STORY_GRAMMAR.md` for reading. It checks every count against the document's
own index. The document leaves modifiers and opposing forces unnumbered, so they get codes here
(X01–X20, O01–O08, in document order, marked `coded_here`).

`data/story_grammar/quest_rules.yaml` is how Anima uses it. It's authored, not imported. For
each quest type it holds:

- the words that mark it in an authored quest;
- the giver's usual motivation and arc;
- what the giver says when the quest is reported done;
- the objective a resolution tends to open next.

With that:

- **Every authored quest gets a frame** (`roles/grammar.py`). The Bitter Well is Q36
  Investigate, changing *understanding or truth*: Knowledge motive, Mystery arc, Hidden-objective
  modifier. Cellar Trouble's "Clear it out." is Q21 Defeat, even though it also mentions tunnels.
  The frame rides on the quest block the game receives (`quest.grammar`).
- **Reported successes are acknowledged per objective type.** Retrieve gets "You have it? Let me
  see."; Investigate gets "So, what did you find?".
- **Resolutions open the next problem** (section 16, `roles/emergence.py`,
  `GET /quests/{id}/follow_up`). A resolved quest proposes the follow-up its type tends to open,
  under conflict D50, *success that creates a new problem*. It goes to the NPC whose goals it
  touches most: Pip's stone trade proposes having the stone looked at, and it goes to Mara, the
  merchant. These are proposals only; the game or the Story Director decides.

## Results (2026-11-28)

`python bench_roles.py`; no model, no GPU.

**Precision set** (`tests/data/roles_precision.yaml`): 70 lines in four buckets (in scope / needs
the model / near-miss / guard overreach), written before the layer existed and then used to fix
it.

- 97.7% precision, 100% recall, 0 false positives.
- The one "wrong" item is the test, not the reply. Old Bones' job offer is correct but doesn't
  use the word ("informant") the test guessed. The test is left as written.

**Held-out set** (`tests/data/roles_holdout.yaml`): 36 lines on NPCs and worlds never run while
tuning (Brom, Thessa, Varro, Moses).

- **First run: 88.2% precision, 72.7% recall.** That is the honest number.
- Fixes followed from that run:
  - a "what do you *verb*" check;
  - irregular past tenses (find/found, see/saw);
  - durations like "since midwinter";
  - "how's the inn doing";
  - soft declines;
  - offers of help;
  - greeting plus a name;
  - why-questions about the NPC sent to the model.
- After the fixes: 100% / 100%, but no longer held out.

**The stress-100** (`benchmark_100_scenarios.py`, the set the models were graded on):

| | answered without a model | pass | time per line |
|---|---|---|---|
| Llama 3.2 3B + postgen | 0 | 68 | 13.7 s |
| Llama 3.2 3B variant B + postgen | 0 | 78 | 10.5 s |
| Qwen 2.5 0.5B variant B + postgen | 0 | 86 | 3.7 s |
| **roles first** | **93** | 86 of the 93 (all 93 with the check fixed) | 0.6 ms |

- The other 7 go to the model as before.
- The check has a bug. `_in_character` tests `"ai" in dialogue`, so any reply containing the
  letters a-i ("pl**ai**nly", "w**ai**t", "ag**ai**n") fails as breaking character. All 7
  failures among the rules answers are that bug. The bench reports both scores.

**Live** (real NPCEngine, PIE + Qwen3 0.6B on CPU):

- Rules turns took 0.01 s; model turns took 5–6.5 s.
- Trust and turn count updated on rules turns.
- Conversation memory held all four turns.

## Known limits

- **Secrets the profile doesn't mark.** "Secret" means a gated fact or a personal fact worded as
  one. Mara's "Knows Kael suspects her of selling counterfeit steel -- she does" is plain
  knowledge in her profile, so the rules will confess it. The model had the same access.
  Profiles should gate what an NPC hides.
- **English only.** The acts are English patterns. Another language needs its own pattern set.
  The archetype lines in `roles.yaml` are data and can be translated.
- **Plain lines.** Facts are read out close to how the profile wrote them, and the first-person
  rewrite is rule-based. Most facts come out right. Shapes it doesn't know are left in third
  person, which is still grammatical.
- **Follow-up quest text is templated** and plain. Dressing it up is a fair job for the model,
  where wanted.

## Using it

- `config.yaml`: set `roles: {mode: first}` (the default) or `roles: {mode: off}`, which sends
  every line to the model as before.
- A world can add or override archetypes in `<world>/roles.yaml`, with the same shape as
  `data/roles/roles.yaml`.
- `GET /roles/stats` shows how many lines the rules answered versus the model, plus the last
  routing decision and its reason.
- `GET /quests/{id}/follow_up` returns the proposed next quest.
- Tests: `python tests/test_roles.py` (offline, with the precision floors), and
  `python bench_roles.py [-v] [--set tests/data/roles_holdout.yaml]`.
