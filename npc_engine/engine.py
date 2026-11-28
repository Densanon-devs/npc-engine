"""
NPC Engine — The main orchestrator that wraps PIE with NPC intelligence.

Composition pattern:
  - Owns a PIE PluginIntelligenceEngine instance
  - Registers NPC capabilities into PIE's CapabilityRegistry
  - Injects custom few-shot examples into PIE's ExpertRouter
  - Wraps process() to add gossip propagation and trust ripple
  - PIE is NOT modified — all extension via its public API
"""

import logging
import os
from pathlib import Path

from npc_engine.bridge import PluginIntelligenceEngine, NPC_ENGINE_ROOT
from npc_engine.config import NPCEngineConfig
from npc_engine.experts.examples import FewShotLoader
from npc_engine.experts.npc_experts import register_npc_experts
from npc_engine.postgen import (
    load_world_fabrication_blocklist,
    load_world_fallbacks,
    load_world_known_terms,
    load_world_real_world_blocklist,
    register_world_npcs,
    reset_fabrication_blocklist,
    reset_real_world_blocklist,
    reset_world_fallbacks,
    reset_world_known_terms,
    reset_world_npcs,
    validate_and_repair,
)
from npc_engine.social.network import SocialGraph
from npc_engine.social.propagation import GossipPropagator
from npc_engine.social.reputation import ReputationRipple

logger = logging.getLogger("NPCEngine")


def use_npc_engine_capabilities() -> None:
    """Make PIE build npc-engine's capabilities, not its own older copies.

    PIE keeps its own capability registry and copies, so what npc-engine registers never
    reached the managers PIE builds: set_mood crashed (no pin_mood), the relational guard's
    hostility streak and staged trust recovery never ran (PIE's trust lacks them), and
    gossip was skipped as an unknown capability. The other copies are identical apart from
    their import line. PIE's are imported first so they can't replace these afterwards.
    """
    import engine.capabilities  # noqa: F401
    from engine.npc_capabilities import CapabilityRegistry
    from npc_engine import capabilities as ours
    for cls in (ours.ScratchpadCapability, ours.TrustCapability, ours.EmotionalStateCapability,
                ours.GoalsCapability, ours.KnowledgeGateCapability, ours.GossipCapability):
        CapabilityRegistry.register(cls)


use_pinned_moods = use_npc_engine_capabilities  # the name the set_mood fix shipped under


class NPCEngine:
    """
    NPC intelligence layer built on PIE.

    Usage:
        engine = NPCEngine("config.yaml")
        engine.initialize()
        response = engine.process("Hello, who are you?", npc_id="noah")
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config = NPCEngineConfig.load(config_path)

        # Resolve PIE config path
        pie_config = self.config.pie_config
        if not pie_config:
            pie_config = str(NPC_ENGINE_ROOT.parent / "plug-in-intelligence-engine" / "config.yaml")

        # Create PIE engine instance
        self.pie = PluginIntelligenceEngine(config_path=pie_config, dry_run=False)

        # Override PIE's NPC paths with our world directory. PIE's
        # __init__ already created an NPCKnowledgeManager from PIE's
        # own config, so we must also re-create the manager pointing
        # at our world's profiles directory — otherwise PIE loads
        # the wrong NPC set.
        self.pie.config.npc.enabled = True
        self.pie.config.npc.profiles_dir = self.config.profiles_dir
        self.pie.config.npc.state_dir = self.config.state_dir
        self.pie.config.npc.world_name = self.config.world_name

        from npc_engine.knowledge import NPCKnowledgeManager
        self.pie.npc_knowledge = NPCKnowledgeManager(self.config.profiles_dir)

        # ── Per-world postgen configuration ──────────────────────
        # Five layers are configurable per world. Each resets to a
        # documented default first so previous-world state doesn't
        # bleed (multi-world processes — tests, multi-world hosts).
        # All loaders are graceful on missing YAML.

        # 1. Vocabulary for the hallucination detector (Layer 15)
        reset_world_known_terms()
        load_world_known_terms(self.config.world_dir)

        # 2. NPC name registry for wrong-identity / wrong-addressee
        # (Layers 2 + 3). Auto-derived from loaded profiles — no
        # per-world YAML needed. Previously hardcoded to Ashenvale.
        reset_world_npcs()
        npc_names = []
        try:
            profiles = getattr(self.pie.npc_knowledge, "profiles", {}) or {}
            for npc in profiles.values():
                # Each value can be an NPCKnowledge instance or a raw
                # dict depending on the manager's storage choice; try
                # both.
                profile_data = getattr(npc, "profile", None) or (
                    npc if isinstance(npc, dict) else None
                )
                if not profile_data:
                    continue
                name = profile_data.get("identity", {}).get("name", "")
                if name:
                    npc_names.append(name)
        except Exception:
            logger.exception("Failed to enumerate NPC names for wrong-identity registry")
        if npc_names:
            register_world_npcs(npc_names)
            logger.info(f"Registered {len(npc_names)} NPC names for wrong-identity detection")

        # 3. Fallback dialogues (5 canonical responses for guard-fired
        # paths). Per-world override lets pirate/sci-fi/biblical worlds
        # ship theme-appropriate fallbacks instead of medieval-fantasy.
        reset_world_fallbacks()
        load_world_fallbacks(self.config.world_dir)

        # 4. Real-world entity blocklist (the Putin/London/Tesla
        # backstop). Per-world override supports card-game worlds
        # (`remove: [trump]`), historical-fiction (`remove: [biden,
        # obama, ...]`), and customer-specific extensions.
        reset_real_world_blocklist()
        load_world_real_world_blocklist(self.config.world_dir)

        # 5. Fabrication blocklist (Vexnoria / chosen one / etc.).
        # Per-world override for high-fantasy games where "the chosen
        # one" is canonical lore.
        reset_fabrication_blocklist()
        load_world_fabrication_blocklist(self.config.world_dir)

        if self.config.active_npc:
            self.pie.config.npc.active_profile = self.config.active_npc

        # Post-generation validation & repair (on by default)
        self.postgen_enabled = True

        # Relational guard (tier-violation suppression + respectful
        # withdrawal on sustained hostility). Opt-in, default OFF —
        # same rollout pattern as NPC_ENGINE_PERSONALITY_AUDIT.
        self.relational_guard_enabled = (
            os.environ.get("NPC_ENGINE_RELATIONAL_GUARD", "0") == "1"
        )

        # Social systems (initialized after PIE loads)
        self.social_graph: SocialGraph | None = None
        self.gossip_propagator: GossipPropagator | None = None
        self.reputation_ripple: ReputationRipple | None = None

        # Few-shot loader
        self.few_shot_loader: FewShotLoader | None = None

        # Story Director (world-level narrative overseer, set up in initialize())
        self.story_director = None

        # Roles first (npc_engine/roles): answers what the role settles without the model.
        # Built in initialize() once profiles are loaded; `route_stats` counts who answered.
        self.roles = None
        self.route_stats = {"roles": 0, "model": 0}
        self.last_route: dict = {}

    def initialize(self) -> None:
        """Initialize PIE engine, register capabilities, inject examples, load social graph."""
        # Register npc-engine's capabilities into PIE's registry
        # (importing the package auto-registers via decorators)
        import npc_engine.capabilities  # noqa: F401
        use_npc_engine_capabilities()

        # Initialize PIE (loads model, router, modules, memory, etc.)
        self.pie.initialize()

        # Load custom few-shot examples and inject into PIE's expert system
        self.few_shot_loader = FewShotLoader(self.config.examples_dir)
        expert_count = register_npc_experts(
            self.pie.expert_router,
            self.few_shot_loader,
            self.pie.npc_knowledge.profiles,
        )
        logger.info(f"Registered/updated {expert_count} NPC experts with custom examples")

        # Load social graph
        self.social_graph = SocialGraph(self.config.world_yaml)
        if self.social_graph.connections:
            logger.info(f"Social graph: {len(self.social_graph.connections)} connections")

            self.gossip_propagator = GossipPropagator(
                self.social_graph, self.config.gossip,
            )
            self.reputation_ripple = ReputationRipple(
                self.social_graph, self.config.trust_ripple,
            )
        else:
            logger.info("No social graph configured — gossip disabled")

        # Roles first — model-free answers from role + profile + story grammar.
        if self.config.roles_mode != "off":
            from npc_engine.postgen import WORLD_KNOWN_TERMS
            from npc_engine.roles import RoleResponder
            self.roles = RoleResponder(
                {nid: self._role_profile(n) for nid, n in self.pie.npc_knowledge.profiles.items()},
                world_dir=self.config.world_dir, known_terms=WORLD_KNOWN_TERMS,
            )
            logger.info("Roles-first layer on (roles_mode=%s)", self.config.roles_mode)

        # Story Director — world-level narrative overseer.
        # Must be last: needs base_model loaded (via pie.initialize()) and
        # NPC profiles available for world snapshots.
        from npc_engine.story_director import StoryDirector
        self.story_director = StoryDirector(self)
        logger.info(
            f"Story Director ready "
            f"(examples={len(self.story_director._examples)}, "
            f"lore={'yes' if self.story_director._lore_text else 'no'})"
        )

    def process(self, user_input: str, npc_id: str = None) -> str:
        """
        Process player input and return NPC response.

        Pipeline:
          1. Switch NPC if specified
          2. Delegate to PIE (routing, experts, capabilities, generation)
          3. Post-generation validation & repair (identity, hallucination, events, etc.)
          4. Gossip propagation + trust ripple

        Set self.postgen_enabled = False to skip step 3 (raw model output).
        """
        # Switch NPC if specified
        if npc_id:
            self.pie.config.npc.active_profile = npc_id
            self.pie.config.npc.enabled = True

        active_npc = self.pie.config.npc.active_profile

        # Ensure the capability manager exists BEFORE process() so
        # build_context runs and populates shared_state (especially
        # the topic_gate fields that postgen reads).
        if active_npc:
            self._ensure_capability_manager(active_npc)
            # Force knowledge_gate.build_context NOW so that
            # query_on_topic + redirect_message are set in
            # shared_state BEFORE postgen runs. PIE's router may
            # skip the NPC capability path for some queries (routing
            # to math/code), which means build_context never fires
            # during process(). We call it explicitly here.
            mgr = self.pie.capability_managers.get(active_npc)
            if mgr and "knowledge_gate" in mgr.capabilities:
                kg = mgr.capabilities["knowledge_gate"]
                kg.build_context(user_input, mgr.shared_state)

        # Roles first: when the NPC's role, profile and the story grammar settle the line, answer
        # it without the model (and without postgen, which repairs model output). Otherwise the
        # line goes to PIE exactly as before.
        response = self._roles_first(active_npc, user_input) if active_npc else None
        via_roles = response is not None

        # Delegate to PIE's full pipeline (handles routing, experts,
        # capabilities, quest injection, caching, memory — everything)
        if not via_roles:
            response = self.pie.process(user_input)

        # Post-generation validation & repair — catches common model failures
        # (identity bleed, hallucination, echo, meta-gaming, OOD, etc.)
        if self.postgen_enabled and active_npc and not via_roles:
            try:
                npc = self.pie.npc_knowledge.get(active_npc)
                profile = None
                events = []
                if npc:
                    # Build a profile dict for the post-processor
                    profile = {
                        "identity": npc.identity,
                        "world_facts": npc.world_facts,
                        "personal_knowledge": npc.personal_knowledge,
                        "active_quests": [
                            {"id": q.id, "name": q.name, "description": q.description,
                             "status": q.status, "reward": q.reward,
                             "objectives": q.objectives}
                            for q in npc.quests
                        ],
                    }
                    events = [e.description for e in npc.events[-3:]]
                # Phase 5a — build identity sets for the postgen
                # name guard. player_known_names is what THIS NPC
                # is allowed to call the player; all_player_names
                # is every identity any NPC knows the player under
                # (the detection pool). Both are empty when no NPC
                # has met the player yet, which makes the guard a
                # no-op — backward-compat with pre-5a callers.
                player_known_names: set[str] = set()
                all_player_names: set[str] = set()
                if npc:
                    pk = getattr(npc, "player_knowledge", None) or {}
                    player_known_names = {
                        str(n).lower()
                        for n in pk.get("known_as", [])
                        if isinstance(n, str)
                    }
                for _nid, _n in self.pie.npc_knowledge.profiles.items():
                    _pk = getattr(_n, "player_knowledge", None) or {}
                    for _name in _pk.get("known_as", []):
                        if isinstance(_name, str):
                            all_player_names.add(str(_name).lower())
                # Museum topic gate — if the knowledge_gate
                # capability flagged the query as off-topic, pull
                # the redirect message from the shared_state so the
                # postgen layer can enforce it. Also signal
                # topic_gate_active so postgen skips the
                # hallucination + OOD detectors (museum content is
                # the NPC's domain, not a hallucination).
                topic_redirect: str | None = None
                topic_gate_active = False
                mgr = self.pie.capability_managers.get(active_npc)
                if mgr:
                    kg_state = mgr.shared_state.get("knowledge_gate", {})
                    if "query_on_topic" in kg_state:
                        topic_gate_active = True
                        if not kg_state.get("query_on_topic", True):
                            topic_redirect = kg_state.get("redirect_message")
                # Relational guard — trust snapshot for this turn.
                # PIE runs process_all_responses before we get here,
                # so consecutive_negative already includes this turn.
                trust_state: dict | None = None
                if self.relational_guard_enabled and mgr:
                    ts = mgr.shared_state.get("trust")
                    if isinstance(ts, dict):
                        trust_state = ts
                response = validate_and_repair(
                    response, npc_id=active_npc, profile=profile,
                    user_input=user_input, events=events,
                    player_known_names=player_known_names,
                    all_player_names=all_player_names,
                    topic_redirect=topic_redirect,
                    topic_gate_active=topic_gate_active,
                    trust_state=trust_state,
                    relational_guard=self.relational_guard_enabled,
                )
            except Exception as e:
                logger.debug(f"Postgen error (using raw response): {e}")

        # Post-generation: gossip propagation
        if active_npc and self.gossip_propagator:
            self.gossip_propagator.propagate(
                source_npc=active_npc,
                player_input=user_input,
                npc_response=response,
                knowledge_manager=self.pie.npc_knowledge,
                capability_managers=self.pie.capability_managers,
            )

        # Post-generation: trust ripple
        if self.reputation_ripple and self.pie.capability_managers:
            self.reputation_ripple.process(self.pie.capability_managers)

        # Dialogue auto-feed — let the Story Director observe player
        # dialogue turns so it reacts on the next tick. No-op if the
        # director isn't initialized or active_npc is unknown. We swallow
        # any errors here — the dialogue path must not fail because the
        # overseer can't record.
        if self.story_director is not None and active_npc and user_input:
            try:
                self.story_director.record_player_action(
                    text=f"Player said to {active_npc}: {user_input}",
                    target=active_npc,
                )
            except Exception as e:
                logger.debug(f"Story Director dialogue auto-feed failed: {e}")

        return response

    # ── Roles first ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _role_profile(npc) -> dict:
        """An NPCKnowledge as the profile dict the role layer reads (the NPC YAML shape), with
        the Director's runtime facts and quests included."""
        return {
            "identity": dict(getattr(npc, "identity", {}) or {}),
            "world_facts": list(getattr(npc, "world_facts", []) or []),
            "personal_knowledge": list(getattr(npc, "personal_knowledge", []) or []),
            "dynamic_world_facts": list(getattr(npc, "dynamic_world_facts", []) or []),
            "dynamic_personal_knowledge": list(getattr(npc, "dynamic_personal_knowledge", []) or []),
            "active_quests": [
                {"id": q.id, "name": q.name, "description": q.description, "status": q.status,
                 "reward": q.reward, "objectives": list(q.objectives or [])}
                for q in getattr(npc, "quests", []) or []
                if getattr(q, "status", "available") not in ("failed", "locked", "refused")
            ],
            "capabilities": dict(getattr(npc, "capability_configs", {}) or {}),
        }

    def _roles_first(self, npc_id: str, user_input: str):
        """The role layer's reply as the JSON string the game receives, or None to use the model.
        A rules reply still runs the capabilities' post-processing (trust, mood, scratchpad) and
        goes into PIE's conversation memory, so the next model turn sees it."""
        if self.roles is None:
            return None
        npc = self.pie.npc_knowledge.get(npc_id)
        if npc is None:
            return None
        from npc_engine.roles import Deferral, NPCState
        import json
        self.roles.profiles[npc_id] = self._role_profile(npc)
        mgr = self._ensure_capability_manager(npc_id)
        caps = mgr.capabilities if mgr else {}
        # A curator's topic gate outranks the role layer: an off-topic line gets the redirect,
        # which postgen applies on the model path.
        kg_state = (mgr.shared_state.get("knowledge_gate", {}) if mgr else {}) or {}
        if kg_state.get("query_on_topic") is False:
            self.route_stats["model"] += 1
            self.last_route = {"via": "model", "npc": npc_id, "reason": "off-topic for the topic gate"}
            return None
        trust_cfg = (npc.capability_configs or {}).get("trust", {}) or {}
        thresholds = trust_cfg.get("thresholds", {}) or {}
        state = NPCState(
            trust=int(getattr(caps.get("trust"), "level", trust_cfg.get("initial_level", 50))),
            trusted_at=int(thresholds.get("trusted", 75)),
            wary_below=int(thresholds.get("neutral", 25)),
            mood=str(getattr(caps.get("emotional_state"), "mood", "") or ""),
            unlocked=set(getattr(caps.get("knowledge_gate"), "unlocked_ids", set()) or set()),
            quest_status={q.id: q.status for q in npc.quests},
            events=[e.description for e in npc.events[-3:]],
        )
        try:
            out = self.roles.respond(npc_id, user_input, state)
        except Exception:
            logger.exception("Roles layer failed; using the model")
            out = Deferral("roles layer error")
        if isinstance(out, Deferral):
            self.route_stats["model"] += 1
            self.last_route = {"via": "model", "npc": npc_id, "reason": out.reason}
            return None
        response = json.dumps(out.as_dict())
        self.route_stats["roles"] += 1
        self.last_route = {"via": "roles", "npc": npc_id, "act": out.act}
        if mgr and mgr.capabilities:
            try:
                mgr.build_all_contexts(user_input, token_budget=200)
                mgr.process_all_responses(response, user_input)
            except Exception:
                logger.exception("Capability post-processing failed for a roles reply")
        if mgr:
            response = self._relational_guard_roles(npc_id, mgr, response)
        try:
            self.pie.memory.add_interaction("user", user_input)
            self.pie.memory.add_interaction("assistant", response)
        except Exception:
            logger.debug("PIE memory unavailable for a roles reply")
        return response

    def _relational_guard_roles(self, npc_id: str, mgr, response: str) -> str:
        """The relational guard's two checks for a roles reply, which skips postgen: withdrawal on
        a hostility streak (this turn included, counted by the trust capability just now), and no
        warm reply below the wary line. Off unless NPC_ENGINE_RELATIONAL_GUARD is set."""
        if not self.relational_guard_enabled:
            return response
        ts = mgr.shared_state.get("trust")
        if not isinstance(ts, dict):
            return response
        import json
        from npc_engine.postgen import (TIER_GUARD_FALLBACK, WITHDRAWAL_STREAK_THRESHOLD,
                                        build_withdrawal, detect_tier_violation)
        streak = int(ts.get("consecutive_negative", 0) or 0)
        if streak >= WITHDRAWAL_STREAK_THRESHOLD:
            self.last_route["guard"] = "withdrawal"
            return json.dumps(build_withdrawal(streak))
        try:
            dialogue = json.loads(response).get("dialogue", "")
        except (ValueError, AttributeError):
            return response
        if detect_tier_violation(dialogue, int(ts.get("level", 100) or 0)):
            self.last_route["guard"] = "tier"
            return json.dumps(TIER_GUARD_FALLBACK)
        return response

    def propose_follow_up(self, quest_id: str) -> dict:
        """The quest a resolved quest's consequences open (story grammar, section 16), proposed to
        the NPC whose goals it touches most. Proposes only: adding it is the caller's decision."""
        from npc_engine.roles.emergence import follow_up
        profiles = {nid: self._role_profile(n) for nid, n in self.pie.npc_knowledge.profiles.items()}
        for nid, p in profiles.items():
            for q in p["active_quests"]:
                if q["id"] == quest_id:
                    prop = follow_up(q, nid, profiles)
                    return prop or {"error": f"no follow-up rule for quest '{quest_id}'"}
        return {"error": f"Quest '{quest_id}' not found"}

    def get_route_stats(self) -> dict:
        """How many lines the role layer answered and how many went to the model."""
        total = sum(self.route_stats.values())
        return {**self.route_stats, "total": total,
                "roles_share": round(self.route_stats["roles"] / total, 3) if total else 0.0,
                "mode": self.config.roles_mode, "last": self.last_route}

    def switch_npc(self, npc_id: str) -> dict:
        """Switch the active NPC. Returns NPC info dict."""
        if npc_id not in self.pie.npc_knowledge.profiles:
            available = list(self.pie.npc_knowledge.profiles.keys())
            raise ValueError(f"NPC '{npc_id}' not found. Available: {available}")

        self.pie.config.npc.active_profile = npc_id
        self.pie.config.npc.enabled = True

        npc = self.pie.npc_knowledge.get(npc_id)
        return {
            "id": npc_id,
            "name": npc.identity.get("name", npc_id),
            "role": npc.identity.get("role", ""),
            "capabilities": list(npc.capability_configs.keys()),
        }

    def list_npcs(self) -> list[dict]:
        """List all available NPCs."""
        npcs = []
        for npc_id, npc in self.pie.npc_knowledge.profiles.items():
            npcs.append({
                "id": npc_id,
                "name": npc.identity.get("name", npc_id),
                "role": npc.identity.get("role", ""),
                "capabilities": list(npc.capability_configs.keys()),
            })
        return npcs

    def get_npc_state(self, npc_id: str) -> dict:
        """Get an NPC's current capability state.
        Lazy-creates the CapabilityManager if it doesn't exist yet,
        which triggers loading persisted state from disk."""
        mgr = self.pie.capability_managers.get(npc_id)
        if not mgr:
            # Try to create the manager (which loads saved state from disk)
            npc = self.pie.npc_knowledge.get(npc_id)
            if npc:
                mgr = self._ensure_capability_manager(npc_id)
            if not mgr:
                return {"npc_id": npc_id, "capabilities": {}, "shared_state": {}}

        cap_states = {}
        for name, cap in mgr.capabilities.items():
            cap_states[name] = cap.get_state()

        return {
            "npc_id": npc_id,
            "turn_count": mgr.turn_count,
            "capabilities": cap_states,
            "shared_state": mgr.shared_state,
        }

    def inject_event(self, description: str, npc_id: str = None) -> None:
        """Inject a world event. If npc_id is set, targets one NPC; otherwise all."""
        if npc_id:
            self.pie.npc_knowledge.inject_event(npc_id, description)
        else:
            self.pie.npc_knowledge.inject_global_event(description)

    # ── Game Engine State Mutation API ─────────────────────────

    def _ensure_capability_manager(self, npc_id: str):
        """Ensure a capability manager exists for this NPC (lazy-create if needed)."""
        if npc_id not in self.pie.capability_managers:
            npc = self.pie.npc_knowledge.get(npc_id)
            if npc and npc.capability_configs:
                self.pie._get_capability_manager(npc_id, npc)
        return self.pie.capability_managers.get(npc_id)

    def accept_quest(self, quest_id: str, quest_name: str, given_by: str) -> dict:
        """Player accepts a quest. Updates quest tracker and NPC quest status."""
        self.pie.player_quests.accept_quest(quest_id, quest_name, given_by)

        # Update NPC's quest status
        npc = self.pie.npc_knowledge.get(given_by)
        if npc:
            npc.update_quest(quest_id, "active")

        return {"accepted": quest_id, "given_by": given_by}

    def complete_quest(self, quest_id: str) -> dict:
        """Player completes a quest. Triggers trust boost and gossip.

        Tries the ``player_quests`` tracker first (formal accept →
        complete pathway). If the quest isn't tracked there — common
        when the Director dispatches a quest that the player completes
        without a formal ``/quests/accept`` step — the method STILL
        scans every NPC's quest list and flips any matching quest to
        ``completed``. This ensures the Director's Phase 3a prereq
        checks (which read ``Quest.status`` directly) see the
        completion regardless of the player-tracker pathway.
        """
        # Find which NPC gave this quest — check both the tracker
        # AND the NPC quest lists so we can flip status even when
        # the tracker doesn't have it.
        given_by = None
        for q in self.pie.player_quests.active_quests:
            if q["id"] == quest_id:
                given_by = q.get("given_by", "")
                break

        tracker_ok = self.pie.player_quests.complete_quest(quest_id)

        # Always try to flip the NPC's Quest.status to "completed".
        # Walk all profiles if given_by is unknown — the quest might
        # live on an NPC the tracker never recorded.
        npc_flipped = False
        if given_by:
            npc = self.pie.npc_knowledge.get(given_by)
            if npc:
                npc_flipped = npc.update_quest(quest_id, "completed")
        if not npc_flipped:
            for _nid, _npc in self.pie.npc_knowledge.profiles.items():
                if _npc.update_quest(quest_id, "completed"):
                    given_by = given_by or _nid
                    npc_flipped = True
                    break

        if not tracker_ok and not npc_flipped:
            return {"error": f"Quest '{quest_id}' not found"}

        # A completed quest moves the giver: trust up, word of it travels, the ripple follows.
        # (This block sat after the return above, unreachable, so completions changed nothing.)
        if given_by:
            # Trust boost for completing a quest
            mgr = self._ensure_capability_manager(given_by)
            if mgr and "trust" in mgr.capabilities:
                trust_cap = mgr.capabilities["trust"]
                trust_cap.level = min(100, trust_cap.level + 10)
                mgr.shared_state.setdefault("trust", {})["level"] = trust_cap.level
                mgr.save_state()

            # Propagate quest completion gossip
            if self.gossip_propagator:
                from npc_engine.social.propagation import GossipFact
                fact = GossipFact(
                    text=f"The stranger completed a quest for {given_by}",
                    category="quest",
                    significance=0.8,
                    source_npc=given_by,
                )
                targets = self.gossip_propagator._walk_graph(given_by, fact)
                for target_npc, adjusted_fact in targets:
                    self.gossip_propagator._inject_gossip(
                        target_npc, adjusted_fact,
                        self.pie.npc_knowledge, self.pie.capability_managers,
                    )

            # Trust ripple
            if self.reputation_ripple:
                self.reputation_ripple.process(self.pie.capability_managers)

        return {"completed": quest_id, "given_by": given_by or "unknown"}

    def adjust_trust(self, npc_id: str, delta: int, reason: str = "") -> dict:
        """Directly adjust an NPC's trust level. For game-triggered events."""
        mgr = self._ensure_capability_manager(npc_id)
        if not mgr or "trust" not in mgr.capabilities:
            return {"error": f"NPC '{npc_id}' has no trust capability"}

        trust_cap = mgr.capabilities["trust"]
        old_level = trust_cap.level
        trust_cap.level = max(0, min(100, trust_cap.level + delta))
        mgr.shared_state.setdefault("trust", {})["level"] = trust_cap.level
        mgr.save_state()

        # Ripple if significant
        if abs(delta) >= 3 and self.reputation_ripple:
            self.reputation_ripple.process(self.pie.capability_managers)

        return {
            "npc_id": npc_id,
            "old_level": old_level,
            "new_level": trust_cap.level,
            "delta": delta,
            "reason": reason,
        }

    def add_scratchpad_entry(self, npc_id: str, text: str,
                             importance: float = 0.7) -> dict:
        """Add a fact to an NPC's scratchpad. For game-triggered memories."""
        mgr = self._ensure_capability_manager(npc_id)
        if not mgr or "scratchpad" not in mgr.capabilities:
            return {"error": f"NPC '{npc_id}' has no scratchpad capability"}

        scratchpad = mgr.capabilities["scratchpad"]
        from npc_engine.capabilities.scratchpad import ScratchpadEntry
        entry = ScratchpadEntry(
            text=text,
            turn=scratchpad._turn,
            importance=importance,
        )
        scratchpad._add_entry(entry)
        mgr.save_state()

        return {
            "npc_id": npc_id,
            "added": text,
            "total_entries": len(scratchpad.entries),
        }

    def set_mood(self, npc_id: str, mood: str, intensity: float = 0.5,
                 pin_turns: int = 3) -> dict:
        """Set an NPC's mood directly. For cutscenes, world events, etc.
        The mood is 'pinned' for pin_turns — it resists being overridden by
        the next model response's emotion extraction."""
        mgr = self._ensure_capability_manager(npc_id)
        if not mgr or "emotional_state" not in mgr.capabilities:
            return {"error": f"NPC '{npc_id}' has no emotional_state capability"}

        emo = mgr.capabilities["emotional_state"]
        old_mood = emo.mood
        emo.pin_mood(mood, intensity, turns=pin_turns)
        mgr.shared_state.setdefault("emotional_state", {}).update({
            "mood": mood,
            "intensity": emo.intensity,
        })
        mgr.save_state()

        return {
            "npc_id": npc_id,
            "old_mood": old_mood,
            "new_mood": mood,
            "intensity": emo.intensity,
        }

    def add_knowledge(self, npc_id: str, fact: str,
                      fact_type: str = "world") -> dict:
        """
        Add a fact to an NPC's knowledge at runtime.
        fact_type: "world" (dynamic_world_facts) or "personal"
        (dynamic_personal_knowledge).

        Runtime injections route into the dynamic lane on NPCKnowledge,
        not the static profile lists. ``build_context`` interleaves
        the two — the Director's newest injections reach the dialogue
        prompt without erasing identity-grounding profile lore. See
        ``NPCKnowledge._combine_static_and_dynamic`` for the rule.
        """
        npc = self.pie.npc_knowledge.get(npc_id)
        if not npc:
            return {"error": f"NPC '{npc_id}' not found"}

        if fact_type == "personal":
            npc.dynamic_personal_knowledge.append(fact)
        else:
            npc.dynamic_world_facts.append(fact)

        return {
            "npc_id": npc_id,
            "added": fact,
            "type": fact_type,
            "total_world_facts": (
                len(npc.world_facts) + len(npc.dynamic_world_facts)
            ),
            "total_personal": (
                len(npc.personal_knowledge) + len(npc.dynamic_personal_knowledge)
            ),
        }

    def unlock_knowledge_gate(self, npc_id: str, gate_id: str) -> dict:
        """Force-unlock a gated fact. For quest rewards, story progression, etc."""
        mgr = self._ensure_capability_manager(npc_id)
        if not mgr or "knowledge_gate" not in mgr.capabilities:
            return {"error": f"NPC '{npc_id}' has no knowledge_gate capability"}

        gate = mgr.capabilities["knowledge_gate"]
        if gate_id in gate.unlocked_ids:
            return {"npc_id": npc_id, "gate_id": gate_id, "status": "already_unlocked"}

        gate.unlocked_ids.add(gate_id)
        mgr.save_state()

        return {"npc_id": npc_id, "gate_id": gate_id, "status": "unlocked"}

    def get_social_graph(self) -> dict:
        """Get social graph data for visualization."""
        if not self.social_graph:
            return {"connections": [], "npcs": []}

        return {
            "npcs": list(self.social_graph.get_all_npcs()),
            "connections": [
                {
                    "from": c.from_id, "to": c.to_id,
                    "relationship": c.relationship,
                    "closeness": c.closeness,
                    "gossip_filter": c.gossip_filter,
                }
                for c in self.social_graph.connections
            ],
            "pending_gossip": self.gossip_propagator.pending_count if self.gossip_propagator else 0,
        }

    @property
    def active_npc(self) -> str:
        return self.pie.config.npc.active_profile or ""

    def add_profile(self, profile_path: str,
                     social_connections: list[dict] = None) -> dict:
        """
        Register a new NPC at runtime — loads a profile YAML into
        PIE's knowledge manager and optionally seeds social graph
        edges. Used by the Phase 2b birth pipeline to inject
        Director-generated NPCs into the live world without
        restarting the engine.

        ``social_connections`` is a list of dicts matching the
        ``world.yaml`` connection schema:
          [{"from": npc_id, "to": "existing_npc",
            "relationship": "acquaintance", "closeness": 0.3,
            "gossip_filter": "all"}, ...]
        Bidirectional edges should be listed explicitly.

        Returns ``{"ok": True, "npc_id": ..., "profile_path": ...}``
        on success, ``{"ok": False, "reason": "..."}`` on failure.
        """
        from npc_engine.knowledge import NPCKnowledge
        path = Path(profile_path)
        if not path.exists():
            return {"ok": False, "reason": f"profile file not found: {path}"}
        npc_id = path.stem
        if npc_id in self.pie.npc_knowledge.profiles:
            return {
                "ok": False,
                "reason": f"npc '{npc_id}' already exists in profiles",
            }
        try:
            npc = NPCKnowledge(str(path))
        except Exception as e:
            return {"ok": False, "reason": f"failed to load profile: {e}"}
        self.pie.npc_knowledge.profiles[npc_id] = npc
        logger.info(
            f"NPCEngine: added profile '{npc_id}' at runtime "
            f"(zone={getattr(npc, 'current_zone', 'global')})"
        )
        # Seed social graph edges if provided
        if social_connections and self.social_graph:
            for conn in social_connections:
                try:
                    self.social_graph.add_connection(conn)
                except Exception as e:
                    logger.warning(
                        f"add_profile: social edge failed: {conn} -> {e}"
                    )
        return {"ok": True, "npc_id": npc_id, "profile_path": str(path)}

    def shutdown(self) -> None:
        """Clean shutdown."""
        try:
            self.pie.shutdown()
        except Exception:
            pass
