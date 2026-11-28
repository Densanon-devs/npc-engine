# NPC Engine

Game NPC dialogue engine that wraps PIE via composition. Adds capabilities (trust, gossip, emotions, goals), social networks, and game engine SDKs (Unity/Godot/Unreal).

**Business model:** PIE is private + Cython-compiled (moat). NPC Engine is MIT (growth). SDKs are free on asset stores — every install needs the compiled server.

## Quick Reference

| Layer | Stack | Entry Point |
|-------|-------|-------------|
| Engine | Python 3.11+, wraps PIE via composition | `npc_engine/engine.py` |
| CLI | Interactive terminal | `python -m npc_engine.cli` |
| API | FastAPI, Uvicorn | `python -m npc_engine.server` |
| SDKs | C# (Unity), GDScript (Godot), C++ (Unreal) | `sdks/` |
| Deploy | Docker + docker-compose | `dist/` |

## Project Structure

```
npc-engine/
├── npc_engine/                  # Main Python package
│   ├── engine.py                # NPCEngine orchestrator (wraps PIE, manages capabilities)
│   ├── bridge.py                # PIE/densanon-core sibling directory imports
│   ├── config.py                # NPC config + YAML loading
│   ├── cli.py                   # Interactive CLI
│   ├── server.py                # FastAPI REST server
│   ├── knowledge.py             # NPC knowledge sheets, quests, events
│   ├── story_director.py        # Cardinal-style overseer + FactLedger
│   ├── predictive_factledger.py # Predictive lane: Beta edge filters + linear activity prior
│   ├── capabilities/            # 6 modular NPC capabilities
│   │   ├── base.py              # Capability ABC + Registry decorator
│   │   ├── scratchpad.py        # Remember facts about player (~60 tokens)
│   │   ├── trust.py             # Relationship tracking (~30 tokens)
│   │   ├── emotional_state.py   # Persistent mood (~25 tokens)
│   │   ├── goals.py             # Personal motivations (~40 tokens)
│   │   ├── knowledge_gate.py    # Gated secrets by trust/quest (~40 tokens)
│   │   └── gossip.py            # Rumors via social graph (~40 tokens)
│   ├── experts/                 # PIE expert system customization
│   │   ├── examples.py          # 3-layer few-shot loader (structural/world/per-NPC)
│   │   ├── npc_experts.py       # NPC expert builder + registration
│   │   └── verifiers.py         # JSON output validation
│   └── social/                  # Cross-NPC systems
│       ├── network.py           # Social graph (connections, reachability)
│       ├── propagation.py       # Gossip spreading with hop decay
│       └── reputation.py        # Trust ripple effects
├── data/worlds/                 # Game world definitions
│   ├── ashenvale/               # Demo world (7 NPCs, medieval)
│   │   ├── world.yaml           # Social graph
│   │   ├── npc_profiles/        # One YAML per NPC
│   │   └── examples/            # Dialogue examples (shared + per-NPC)
│   └── port_blackwater/         # Demo world (3 NPCs, pirate port)
├── data/story_director/         # Story Director assets + runtime
│   ├── ashenvale_lore.md        # Setting bible (lore + narrative rules)
│   ├── examples.yaml            # Few-shot world-state→action pairs
│   ├── FINDINGS.md              # Empirical findings from build iterations
│   ├── state.json               # gitignored: tick state, recent decisions
│   └── fact_ledger.json         # gitignored: embedded fact history
├── sdks/                        # Game engine integrations
│   ├── unity/                   # C# async/await, NPCEngineClient/Server (9 files)
│   ├── godot/                   # GDScript signals+await, autoload singleton (6 files)
│   └── unreal/                  # C++ BlueprintCallable, FHttpModule (10 files)
├── templates/                   # YAML templates for game devs
│   ├── npc_template.yaml
│   ├── world_template.yaml
│   ├── config_template.yaml
│   ├── examples_template.yaml
│   └── player_quests_template.yaml
├── modules/                     # Legacy NPC modules (npc_kael, npc_noah)
├── tests/
│   ├── test_all.py              # Full integration tests (8 test groups)
│   ├── test_story_director.py   # 192 offline + integration smoke
│   └── test_port_blackwater.py  # Port Blackwater scenario tests
├── bench_story_director.py      # Story Director model comparison + sessions
├── stress_director.py           # Per-phase GPU stress harness (--phase {3a|4a|4b|4c|5})
├── e2e_stress.py                # End-to-end scenario suite (gameplay, persistence, identity, reset, etc.)
├── dist/
│   ├── Dockerfile               # Python 3.11 + llama-cpp-python
│   └── docker-compose.yml       # Mounts PIE models + world data
├── config.yaml                  # Default config (points to ashenvale)
├── requirements.txt             # PyYAML, FastAPI, uvicorn
└── README.md                    # User guide (13.5KB)
```

## Commands

```bash
# CLI
python -m npc_engine.cli                                    # Interactive (default: ashenvale)
python -m npc_engine.cli --config examples/port_blackwater_config.yaml

# REST API
python -m npc_engine.server                                 # Port 8000
python -m npc_engine.server --port 9000
# Docs at http://localhost:8000/docs

# Tests
python tests/test_all.py                                    # Full suite (8 test groups)
python tests/test_port_blackwater.py                        # Port Blackwater tests
python tests/test_story_director.py                         # Story Director (192 offline + integration smoke)

# Story Director bench (model comparison, scripted sessions)
python bench_story_director.py --ticks 10 --reset --model qwen_3b
python bench_story_director.py --ticks 10 --reset --model qwen_3b --dialogue-script

# Docker
docker-compose -f dist/docker-compose.yml up                # Requires PIE as sibling dir
```

## Architecture

NPCEngine wraps PIE via **composition, NOT modification**. PIE is a black box.

```
Player Input
  → NPCEngine.process(user_input, npc_id)
    → PIE.process()  [unchanged black box]
      - Routing, expert selection, capabilities context injection, generation
    → Post-generation:
      → GossipPropagator.propagate()  — extract facts, walk social graph, inject to NPCs
      → ReputationRipple.process()    — propagate trust changes through connections
      → story_director.record_player_action()  — auto-feed dialogue to overseer
  → Return Response
```

### How it extends PIE (without modifying it)

1. **Capabilities Registry** — decorator pattern, auto-registers on import. PIE's CapabilityRegistry populated at init.
2. **Custom Few-Shot Examples** — FewShotLoader merges 3 layers (structural + world + per-NPC) into PIE's expert system.
3. **Process Wrapping** — calls `pie.process()` unchanged, then runs gossip + trust ripple post-generation.
4. **Configuration Override** — sets PIE's NPC config (profiles_dir, state_dir, world_name, active_profile).

## Capabilities (6 Modular, Opt-In)

| Capability | Priority | Budget | Purpose |
|------------|----------|--------|---------|
| trust | 90 | 30 tok | Relationship 0-100, thresholds (wary/neutral/friendly/trusted), behavioral effects |
| emotional_state | 80 | 25 tok | Persistent mood, baseline + volatility + decay |
| goals | 70 | 40 tok | Personal motivations, priority 1-10, keyword detection |
| scratchpad | 60 | 60 tok | Remember facts about player, max 10 entries |
| knowledge_gate | 50 | 40 tok | Gated secrets unlocked by trust/quest conditions |
| gossip | 45 | 40 tok | Rumors from social network, filtered by interests |

All capabilities are **programmatic** (rule-based, not model-generated). They inject context pre-generation and update state post-generation via heuristics.

**PIE must build these classes, not its own copies.** PIE has its own capability registry and older copies (`plug-in-intelligence-engine/engine/capabilities/`, no gossip at all). `engine.use_npc_engine_capabilities()` registers npc-engine's six into PIE's registry after PIE's are imported. Until 2026-11-28 only emotional_state was registered, so gossip was skipped as "unknown capability" and trust's hostility streak (relational guard) never ran live. Change capabilities here; a test in `tests/test_set_mood.py` checks PIE builds them.

Trust's +2 return-visit bonus is per visit (first talk, or back after `RETURN_VISIT_GAP_S` = 600 s), not per line.

## Social Systems

### Gossip Propagation
- Extract facts from NPC responses → classify (personal/trade/military/lore/quest)
- Walk social graph from source NPC with configurable `max_hops` (default 2)
- Decay significance per hop (default 0.5), filter by `gossip_filter` per connection
- Inject as events to target NPCs

### Trust Ripple
- Trust changes propagate to connected NPCs by `closeness` factor
- Positive factor: 30%, negative factor: 15%, max ripple: 10 points

## Configuration

**config.yaml** — root level:
```yaml
world_dir: "data/worlds/ashenvale"
world_name: "Ashenvale"
active_npc: "noah"
gossip_rules:
  max_hops: 2
  decay_per_hop: 0.5
  min_significance: 0.2
trust_ripple:
  enabled: true
  positive_factor: 0.3
  negative_factor: 0.15
  max_ripple: 10
```

**world.yaml** — per-world social graph with connections (from, to, relationship, closeness, gossip_filter).

**NPC profiles** — YAML with identity, personality, world_facts, personal_knowledge, active_quests, capabilities config, per-NPC dialogue examples.

## Key Files by Task

### Adding a new NPC
1. Create `data/worlds/{world}/npc_profiles/{npc_id}.yaml` (use `templates/npc_template.yaml`)
2. Add connections in `world.yaml`
3. Optionally add per-NPC examples in `examples/`

### Adding a new world
1. Create `data/worlds/{world_name}/` with `world.yaml`, `npc_profiles/`, `examples/`
2. Create a config YAML pointing to the new world
3. Run: `python -m npc_engine.cli --config your_config.yaml`

### Adding a new capability
1. Create `npc_engine/capabilities/{name}.py` implementing `Capability` ABC
2. Use `@CapabilityRegistry.register` decorator
3. Add config section to NPC profiles under `capabilities.{name}`

### Modifying gossip/trust
- Gossip: `npc_engine/social/propagation.py` + config `gossip_rules`
- Trust ripple: `npc_engine/social/reputation.py` + config `trust_ripple`
- Social graph: `npc_engine/social/network.py`

## Roles first — model where necessary

`npc_engine/roles/` answers the player lines an NPC's role, profile and the story grammar already
settle — greetings, identity, facts (gated by trust), claims, quests, news, refusals — with no
model, in under a millisecond. Everything else (opinions, hypotheticals, feelings, creative asks,
anything the profile doesn't cover) goes to PIE unchanged. **Precision over recall:** a line is
answered only when every sentence is understood and a fact holds the kind of answer asked.
It never changes game state. `config.yaml` `roles: {mode: first|off}`; `GET /roles/stats`.

| File | Job |
|---|---|
| `roles/acts.py` | what a line is doing; open questions and guarded quest acts |
| `roles/facts.py` | retrieval over the profile, trust gates, answer-type checks, claim checks |
| `roles/voice.py` | profile facts into the NPC's own words ("Fought in…" → "I fought…") |
| `roles/library.py` + `data/roles/roles.yaml` | archetypes (guard, innkeeper, smith, merchant, healer, leader, …) and their lines |
| `roles/grammar.py` + `data/story_grammar/` | the Master Taxonomy of Stories & Quests (294 components) and how quests use it |
| `roles/emergence.py` | a resolved quest proposes the next problem (`GET /quests/{id}/follow_up`) |
| `roles/responder.py` | ties it together; returns a reply or a deferral with its reason |

World-building reference: `docs/reference/Master_Taxonomy_of_Stories_and_Quests.docx` →
`python scripts/import_story_grammar.py` → `data/story_grammar/taxonomy.yaml` + `docs/STORY_GRAMMAR.md`.
Tests: `python tests/test_roles.py` (offline); bench: `python bench_roles.py [-v] [--set ...]`.
Full write-up and numbers: `docs/ROLES_FIRST.md`.

## Story Director — Cardinal-style overseer

A world-level narrative AI that watches the world, generates new
quests, drops world facts, and reacts to player behavior. **Not a
Capability** — capabilities are per-NPC dialogue hooks; the Director
is a top-level service owned by `NPCEngine`.

**Shipped phases (v0.3.0):**
- **Core** — tick-based LLM generation, FactLedger, narrative arcs,
  narration mode (prose/terse), bio injection, self-rep retry.
- **Phase 1** — zone layer (active zones, zone locality weighting).
- **Phase 2** — lifecycle (NPC death, birth pipeline, autonomous).
- **Phase 3a** — quest-lines (`quest_lines.yaml`), intent tagging,
  moral-weight refusal, decay-mode timers, auto-refuse (two-layer).
- **Phase 4a** — player activity context (pause/single-action/quest-drop).
- **Phase 4b** — per-NPC quest pacing (cap + cooldown + main-line bypass).
- **Phase 4c** — explicit pause, rolling LLM budget, adaptive next-tick hint.
- **Phase 5a** — identity split (per-NPC player_knowledge, subject_identity
  on ledger entries, witness recording, trust normalization on identity merge).
- **Phase 5b** — visible-feature registry, auto-recognition on first meeting.
- **Phase 5c** — reputation surfacing (`GET /player/reputation`), RUMOURS
  dialogue hint for unrecognized NPCs.
- **Game reset** — `POST /story/reset` (manifest-based soft reset to
  YAML baseline: born removed, deceased revived, all state cleared).
- **Postgen name guard** — unauthorized player-name detection/repair
  auto-wired through `engine.process()`.

### Architectural pattern: Python plans, LLM writes

Every model up to 3B fails at *deciding* which NPC and action kind to
fire on each tick. They fixate on one plot thread, default to `event`
forever, and abuse `target: "all"`. The fix is to take those decisions
out of the model's hands:

| Layer | Owner | Job |
|---|---|---|
| Focus NPC | Python (`_pick_focus_npc`) | Pending player target wins; else round-robin least-recently-touched |
| Action kind | Python (`_pick_action_kind`) | Round-robin `event/quest/fact`; skip quest if NPC has 2+ open quests |
| Story content | LLM (single call) | Given focus NPC + action kind, write the actual story beat |
| Schema enforcement | Python (`_enforce_*` methods) | Override at dispatch if model deviated |
| Fact persistence | `FactLedger` | Embed every injection, surface similarity warnings |
| Contradiction detection | `ContradictionChecker` | Run NLI (`cross-encoder/nli-deberta-v3-small`) on flagged ledger pairs; classify contradiction / entailment / neutral |

This split is the entire reason the Director works on local 3B models.
Without it, Qwen 2.5 3B fixates on one plot thread for 8/10 ticks.
With it, you get balanced action kinds, 6 unique NPC targets in 10
ticks, and 4/4 player reactivity.

### Story Director endpoints

| Endpoint | Purpose |
|---|---|
| `POST /story/tick` | Advance the world by one overseer decision (returns `next_tick_recommended_in_seconds`) |
| `GET /story/state` | Tick count, recent decisions, ledger stats, activity, arc state |
| `POST /story/player_action` | Record a player action (text + npc + trust + quest_completed/accepted + witness_npcs + subject_identity) |
| `POST /story/reset` | Soft-reset to YAML baseline (born NPCs removed, deceased revived, all runtime state cleared) |
| `POST /story/activity` | Set player activity context (in_town/in_combat/in_menu/idle/in_dungeon/wandering/in_dialogue/traveling); appends to the activity-history JSONL (predictive-lane supervision signal) |
| `GET /story/activity` | Current player activity + tick at which it was set |
| `GET /story/predictive` | Read-only predictive-lane state: activity-prior fit status, last next-tick prediction + drift flag, edge-filter counts, drift totals |
| `POST /story/pause` | Hold all future ticks (explicit pause, does not bump tick_count) |
| `POST /story/resume` | Clear explicit pause |
| `GET /story/pause_state` | Pause flag, budget config, trailing-window LLM usage, next-tick hint |
| `POST /story/tick_budget` | Set rolling-window LLM-time cap (max_seconds_per_minute; negative clears) |
| `POST /story/quest_pacing` | Override per-NPC quest pacing caps (max_unoffered, cooldown_ticks) |
| `GET /story/quest_pacing` | Effective pacing values + per-NPC last-dispatch-tick map |
| `POST /story/player_zone` | Set the player's active zones for focus locality |
| `POST /story/npc_zone` | Move a mobile NPC to a new zone |
| `GET /story/zones` | Active zones + every NPC's current_zone |
| `POST /story/npc_death` | Queue a death dispatch (game-authoritative) |
| `GET /story/graveyard` | Deceased NPCs and their death records |
| `POST /story/npc_birth_request` | Queue a birth request for a zone |
| `GET /story/population` | Per-zone alive count + target + min |
| `POST /quests/refuse` | Player refuses a quest (trust hit, ledger entry, decay timer if applicable) |
| `POST /player/auto_refuse` | Set player's auto-refuse intent filter (list of intent tags) |
| `GET /player/auto_refuse` | Current auto-refuse config (dev flag + player intent set) |
| `POST /player/introduce` | Player introduces themselves to an NPC (name + titles → recognized) |
| `POST /player/visible_feature` | Set a player-visible feature (cloak, weapon, etc.) |
| `POST /player/register_feature` | Map a visible feature to an identity for auto-recognition |
| `POST /player/vouched_by` | One NPC vouches the player to another (identity inheritance) |
| `GET /player/identity_state` | Per-NPC player_knowledge + identity trust + feature registry |
| `GET /player/reputation` | Aggregated per-identity known_by + deeds + intent summary |

### Predictive FactLedger lane (v1)

Per `data/story_director/PHASE_PREDICTIVE_FACTLEDGER_PLAN.md`. A
passive forward-predictor that runs inside `tick()` before the
architect plans: Perpetua*-style Beta edge filters over per-NPC
tick-phase cycles + a Being-H0.7-style linear activity prior
(closed-form ridge on ledger-latent → activity pairs harvested from
`POST /story/activity`). Pure NumPy, < 1 ms hot path, no model calls.

- **Behavior-neutral by default.** Cold filters predict exactly 0.5
  and the cold prior is uniform, so every downstream effect is zero.
  Drift (confident disagreement between predicted and reported
  activity) is logged at DEBUG and surfaced on `GET /story/predictive`
  — v1 observes only.
- **Gates:** `NPC_ENGINE_PREDICTIVE_DISABLE=1` removes the layer.
  The one behavior-changing piece — a ≤10% multiplicative nudge on
  arc-proposal cluster scoring from the per-NPC edge priors — is
  **default-off**: the lane merged to master observe-only on
  2026-07-07 (Story Director frozen), so the nudge is inert unless
  `NPC_ENGINE_PREDICTIVE_BOOST=1` is set explicitly. With the boost
  off the Director's decisions are bit-identical to pre-predictive
  behavior; only observation (activity history, `GET /story/predictive`,
  drift logging) is active. Cold filters also produce a boost factor
  of exactly 1.0, so even with the boost on, proposals are unchanged
  until the filters warm.
- **Sidecars** (gitignored, re-derivable): `state.predictive.npz`
  (edge counts + prior matrix, saved on the `_save_state` autosave
  hook) and `state.activity_history.jsonl` (append-only supervision
  log, pruned to 90 days at warm time). Filenames derive from the
  state-file stem so test isolation via STATE_FILE monkey-patching
  covers them.
- **Game reset:** edge filters zeroed, prior matrix kept.
- **Verify:** `python verify_predictive.py` (unit suite + full SD
  suite + behavior-neutrality A/B + plan-conformance checks);
  `python e2e_stress.py --scenario predictive_drift` for the
  real-model drift cycle.

### Adding new lore

Edit `data/story_director/ashenvale_lore.md` (compact setting bible
with standing tensions + narrative rules) and `examples.yaml` (few-shot
world-state→action pairs). Both are reloaded on engine init.

### Per-world story packs

A world can ship its own Director assets at
`data/worlds/<world>/story/{lore.md,examples.yaml,examples_terse.yaml}`.
When a world has its own `story/` directory, `StoryDirector._resolve_paths`
swaps in those files for the defaults at init AND isolates state, ledger,
and arcs into the same per-world `story/` directory. Worlds without a
per-world pack (currently Ashenvale) fall through to the legacy
`data/story_director/` paths so existing tests and benches stay stable.
Port Blackwater is the reference per-world implementation
(`data/worlds/port_blackwater/story/`).

### Director → NPC dialogue: dynamic knowledge lanes

`engine.add_knowledge(npc_id, fact, fact_type)` is how the Director
injects facts into an NPC's view of the world. Two design constraints
collide here:

1. The dialogue prompt builder
   (`NPCKnowledge.build_context` in `engine/npc_knowledge.py`) has a
   small budget — `[Facts: ...]` is capped at 6 entries, `[Personal:
   ...]` at 4. Going over the cap means slower per-turn dialogue.
2. Profile YAML authors put identity-grounding lore in those slots
   (relationships, secrets, defining backstories). The Director's
   runtime injections must not silently push that lore out of the
   prompt.

The fix: `NPCKnowledge` keeps two parallel lanes per slot:

- **Static** — `world_facts`, `personal_knowledge`. Loaded from YAML,
  never mutated at runtime. Holds profile-author content.
- **Dynamic** — `dynamic_world_facts`, `dynamic_personal_knowledge`.
  Empty at load. `engine.add_knowledge` appends here. Not persisted
  to YAML (would corrupt the profile); re-derived from the
  FactLedger on restart.

`build_context` interleaves both lanes via
`_combine_static_and_dynamic(static, dynamic, total_cap,
dynamic_reserve_min)`. When the dynamic lane is empty the result is
exactly `static[:total_cap]` — pre-fix behaviour. When dynamic facts
exist, at least `dynamic_reserve_min` slots are reserved for the
newest dynamic items and the rest go to static items from the front.
World facts: cap 6, reserve 2 (static slots 1–4 always preserved).
Personal: cap 4, reserve 2 (static slots 1–2 always preserved).

There are three NPCKnowledge copies kept in sync by convention:
`npc-engine/npc_engine/knowledge.py` (legacy in-tree),
`densanon-core/densanon/core/npc_knowledge/knowledge.py` (canonical),
and `plug-in-intelligence-engine/engine/npc_knowledge.py` (the runtime
copy PIE actually loads). Editing only one and missing the runtime
copy surfaces as `AttributeError: 'NPCKnowledge' object has no
attribute 'dynamic_world_facts'` in the integration smoke test.

See `data/story_director/FINDINGS.md` § "Personal/world slice fix —
dynamic lanes (2026-04-14)" for the empirical before/after numbers
and the rationale for picking interleave over `[-N:]`.

### Picking a model

| Model | Use when |
|---|---|
| `qwen2.5-3b-instruct-q4_k_m.gguf` | **Production.** Coherent narrative arcs, perfect schema, ~2.5s/tick |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | Latency-critical. Structurally identical at half the latency, more literal content |
| `Llama-3.2-1B-*` | **Don't.** Refuses JSON output entirely on this task |

See `data/story_director/FINDINGS.md` for the full empirical journey.

### SDK development
- Unity: `sdks/unity/` — C# async/await pattern, `NPCEngineClient.cs`
- Godot: `sdks/godot/` — GDScript signals, autoload singleton
- Unreal: `sdks/unreal/` — C++ BlueprintCallable, FHttpModule

## CLI Commands

| Command | Purpose |
|---------|---------|
| `/npc {id}` | Switch active NPC |
| `/caps` | Show active NPC capabilities |
| `/gossip` | Show current gossip |
| `/event {text}` | Inject world event |
| `/graph` | Show social connections |
| `/help` | List commands |
| `/quit` | Exit |

## License System

- Key format: `NPCE-{TIER}-{CUSTOMER_ID}-{EXPIRY}-{SIGNATURE}`
- Tiers: `IND` (indie — 5 NPCs, 3 caps/NPC, log watermark), `COM` (commercial — unlimited)
- Development mode: unlimited (no enforcement without explicit `initialize_license()`)
- Keygen: `tools/keygen.py` (private, never distributed)
- Validation: HMAC-SHA256 in PIE's compiled `engine/license.py`

## densanon-core Dependency

NPC Engine depends on PIE, which imports from `densanon.core.*`. The NPC-specific modules (capabilities, npc_knowledge) are in [densanon-core](https://github.com/densanon-devs/densanon-core) and consumed via PIE's bridge.

## GitHub

- Org: densanon-devs
- Repo: densanon-devs/npc-engine (MIT)
