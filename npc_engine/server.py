"""
NPC Engine — REST API Server.

Game integration endpoints for NPC dialogue, social graph,
gossip propagation, and capability state.

Usage:
    python -m npc_engine.server
    python -m npc_engine.server --port 9000
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger("NPCEngine.server")

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        import os
        config_path = os.environ.get("NPC_ENGINE_CONFIG", "config.yaml")
        from npc_engine.engine import NPCEngine
        _engine = NPCEngine(config_path)
        _engine.initialize()
        logger.info("NPC Engine initialized for API server")
    return _engine


def create_app():
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel
        from typing import Optional
    except ImportError:
        print("FastAPI not installed. Install with: pip install fastapi uvicorn")
        sys.exit(1)

    app = FastAPI(
        title="Anima",
        description="Every NPC has a soul. Game integration API for NPC dialogue with gossip, trust, and capabilities.",
        version="0.3.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request Models ───────────────────────────────────────

    class GenerateRequest(BaseModel):
        prompt: str
        npc_id: Optional[str] = None
        max_tokens: Optional[int] = None
        temperature: Optional[float] = None

    class SwitchRequest(BaseModel):
        npc_id: str

    class EventRequest(BaseModel):
        description: str
        npc_id: Optional[str] = None

    # ── Endpoints ────────────────────────────────────────────

    @app.on_event("startup")
    async def startup():
        get_engine()

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        """Generate NPC dialogue. Optionally specify npc_id to switch first."""
        engine = get_engine()

        if req.max_tokens:
            engine.pie.config.base_model.max_tokens = req.max_tokens
        if req.temperature:
            engine.pie.config.base_model.temperature = req.temperature

        start = time.monotonic()
        response = engine.process(req.prompt, npc_id=req.npc_id)
        elapsed = time.monotonic() - start

        npc_id = req.npc_id or engine.active_npc
        cap_state = engine.get_npc_state(npc_id).get("shared_state", {})

        return {
            "npc_id": npc_id,
            "response": response,
            "generation_time": round(elapsed, 3),
            "capability_state": cap_state,
        }

    @app.get("/npc/list")
    async def npc_list():
        """List all NPCs with capabilities."""
        engine = get_engine()
        return {
            "active": engine.active_npc,
            "world_name": engine.config.world_name,
            "npcs": engine.list_npcs(),
        }

    @app.post("/npc/switch")
    async def npc_switch(req: SwitchRequest):
        """Switch active NPC."""
        engine = get_engine()
        try:
            return engine.switch_npc(req.npc_id)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/npc/{npc_id}/state")
    async def npc_state(npc_id: str):
        """Get NPC capability state."""
        engine = get_engine()
        return engine.get_npc_state(npc_id)

    @app.post("/events/inject")
    async def inject_event(req: EventRequest):
        """Inject world event to one or all NPCs."""
        engine = get_engine()
        engine.inject_event(req.description, npc_id=req.npc_id)
        return {
            "injected": True,
            "target": req.npc_id or "all",
            "event": req.description,
        }

    @app.get("/gossip/graph")
    async def gossip_graph():
        """Get social graph data."""
        engine = get_engine()
        return engine.get_social_graph()

    @app.get("/gossip/{npc_id}")
    async def npc_gossip(npc_id: str):
        """Get rumors an NPC has heard."""
        engine = get_engine()
        state = engine.get_npc_state(npc_id)
        gossip = state.get("capabilities", {}).get("gossip", {})
        return {
            "npc_id": npc_id,
            "rumors": gossip.get("rumors", []),
        }

    @app.get("/quests")
    async def quest_state():
        """Get player quest state."""
        engine = get_engine()
        pq = engine.pie.player_quests
        return {
            "player_name": pq.player_name,
            "active": pq.active_quests,
            "completed": pq.completed_quests,
            "reputation": pq.reputation,
        }

    # ── Game State Mutation Endpoints ────────────────────────

    class QuestAcceptRequest(BaseModel):
        quest_id: str
        quest_name: str
        given_by: str               # NPC ID that gives the quest

    class QuestCompleteRequest(BaseModel):
        quest_id: str

    class TrustAdjustRequest(BaseModel):
        npc_id: str
        delta: int                  # Positive or negative
        reason: Optional[str] = ""  # e.g., "player gave gift", "player stole"

    class ScratchpadRequest(BaseModel):
        npc_id: str
        text: str                   # Fact to remember
        importance: Optional[float] = 0.7  # 0.0-1.0

    class MoodRequest(BaseModel):
        npc_id: str
        mood: str                   # e.g., "angry", "happy", "fearful"
        intensity: Optional[float] = 0.5
        pin_turns: Optional[int] = 3  # how many turns the mood resists model override

    class KnowledgeRequest(BaseModel):
        npc_id: str
        fact: str
        fact_type: Optional[str] = "world"  # "world" or "personal"

    class UnlockGateRequest(BaseModel):
        npc_id: str
        gate_id: str                # ID from the NPC's knowledge_gate config

    class StoryTickRequest(BaseModel):
        max_tokens: Optional[int] = 400
        temperature: Optional[float] = 0.7

    class PlayerActionRequest(BaseModel):
        text: str
        target: Optional[str] = None
        trust_delta: Optional[int] = None
        quest_completed: Optional[str] = None
        quest_accepted: Optional[dict] = None

    class PlayerZoneRequest(BaseModel):
        zones: list[str]   # empty list = clear active zones (world-wide mode)

    class PlayerActivityRequest(BaseModel):
        activity: str   # PlayerActivity enum value (see story_director.py)

    class QuestPacingRequest(BaseModel):
        # Either field null = leave unchanged. Negative = clear override.
        max_unoffered: Optional[int] = None
        cooldown_ticks: Optional[int] = None

    class TickBudgetRequest(BaseModel):
        # Max LLM seconds per trailing 60s window. Negative clears.
        max_seconds_per_minute: float

    class QuestRefuseRequest(BaseModel):
        quest_id: str
        npc_id: str
        reason: Optional[str] = None

    class PlayerAutoRefuseRequest(BaseModel):
        intents: list[str]

    class PlayerIntroduceRequest(BaseModel):
        to_npc: str
        name: str
        titles: Optional[list[str]] = None

    class PlayerVisibleFeatureRequest(BaseModel):
        feature: Optional[str] = None  # null clears

    class PlayerVouchedByRequest(BaseModel):
        voucher_npc: str
        to_npc: str

    class RegisterFeatureRequest(BaseModel):
        feature: str
        identity: str

    class NPCZoneRequest(BaseModel):
        npc_id: str
        zone: str

    class NPCDeathRequest(BaseModel):
        npc_id: str
        cause: Optional[str] = ""
        transfers_quests_to: Optional[str] = None

    class NPCBirthRequest(BaseModel):
        zone: str
        role: Optional[str] = None

    @app.post("/quests/accept")
    async def quest_accept(req: QuestAcceptRequest):
        """Player accepts a quest. Updates tracker and NPC state."""
        engine = get_engine()
        return engine.accept_quest(req.quest_id, req.quest_name, req.given_by)

    @app.post("/quests/complete")
    async def quest_complete(req: QuestCompleteRequest):
        """Player completes a quest. Triggers trust boost and gossip propagation."""
        engine = get_engine()
        result = engine.complete_quest(req.quest_id)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    @app.get("/quests/{quest_id}/follow_up")
    async def quest_follow_up(quest_id: str):
        """The quest this one's resolution opens (story grammar section 16). Proposal only."""
        engine = get_engine()
        result = engine.propose_follow_up(quest_id)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    @app.get("/roles/stats")
    async def roles_stats():
        """How many lines the roles-first layer answered vs. sent to the model."""
        return get_engine().get_route_stats()

    @app.post("/npc/trust")
    async def adjust_trust(req: TrustAdjustRequest):
        """Directly adjust an NPC's trust level. For game-triggered events."""
        engine = get_engine()
        result = engine.adjust_trust(req.npc_id, req.delta, req.reason)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    @app.post("/npc/scratchpad")
    async def add_scratchpad(req: ScratchpadRequest):
        """Add a fact to an NPC's scratchpad memory."""
        engine = get_engine()
        result = engine.add_scratchpad_entry(req.npc_id, req.text, req.importance)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    @app.post("/npc/mood")
    async def set_mood(req: MoodRequest):
        """Set an NPC's mood directly. For cutscenes, world events, etc."""
        engine = get_engine()
        result = engine.set_mood(req.npc_id, req.mood, req.intensity, pin_turns=req.pin_turns)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    @app.post("/npc/knowledge")
    async def add_knowledge(req: KnowledgeRequest):
        """Add a fact to an NPC's knowledge at runtime."""
        engine = get_engine()
        result = engine.add_knowledge(req.npc_id, req.fact, req.fact_type)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    @app.post("/npc/unlock-gate")
    async def unlock_gate(req: UnlockGateRequest):
        """Force-unlock a gated knowledge fact. For quest rewards, story progression."""
        engine = get_engine()
        result = engine.unlock_knowledge_gate(req.npc_id, req.gate_id)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    # ── Story Director (world-level overseer) ───────────────

    @app.post("/story/tick")
    async def story_tick(req: StoryTickRequest):
        """Advance the world story by one overseer decision."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.tick(
            max_tokens=req.max_tokens or 400,
            temperature=req.temperature if req.temperature is not None else 0.7,
        )

    @app.get("/story/state")
    async def story_state():
        """Get the Story Director's current state (tick count, recent decisions)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_state()

    @app.post("/story/reset")
    async def story_reset():
        """Soft-reset the Director + every NPC back to the world's
        initial YAML-authored state. Born NPCs are removed, deceased
        NPCs are restored, all runtime state (ledger, arcs, quest
        progress, identity, pause, budget) is zeroed. Profile YAML
        files are re-read so every NPC returns to its authored
        baseline. Use for 'new game' or 'restart from save'."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.reset_to_initial_state()

    @app.post("/story/player_action")
    async def story_player_action(req: PlayerActionRequest):
        """Record something the player did so the Director reacts next tick.
        Optionally completes or accepts a quest as a side effect."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.record_player_action(
            req.text,
            target=req.target,
            trust_delta=req.trust_delta,
            quest_completed=req.quest_completed,
            quest_accepted=req.quest_accepted,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.post("/story/player_zone")
    async def story_player_zone(req: PlayerZoneRequest):
        """Set the player's active zones. Director focus selection will
        prefer NPCs in these zones and hard-filter quests to them.
        Empty list = world-wide mode (every NPC considered equally)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.set_active_zones(req.zones)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.post("/story/npc_zone")
    async def story_npc_zone(req: NPCZoneRequest):
        """Move a mobile NPC to a new zone. Rejects if the NPC is not
        marked mobile in its profile YAML (stationary NPCs must be
        made mobile via profile edit + reload before they can be
        moved at runtime)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.set_npc_current_zone(req.npc_id, req.zone)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/story/zones")
    async def story_zones():
        """Return the current zone state (active zones + every NPC's
        current_zone) for debug / client-side sync verification."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_zone_state()

    @app.post("/story/activity")
    async def story_activity_set(req: PlayerActivityRequest):
        """Set the player's current activity context. The Director
        uses this to self-pause during combat/menu/idle, force
        single-action ticks during dialogue/wandering, and drop
        'quest' from rotation when the player can't meaningfully
        accept one (dialogue, dungeon, wandering)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.set_player_activity(req.activity)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/story/activity")
    async def story_activity_get():
        """Return the Director's current view of player activity
        (value + tick at which it was last set) for debug / client
        sync verification."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_player_activity()

    @app.get("/story/predictive")
    async def story_predictive_get():
        """Read-only predictive-lane observability: activity-prior
        fit state, last next-tick activity prediction (with drift
        flag), per-edge-filter counts, and drift totals. The lane is
        passive in v1 — this endpoint exposes what it WOULD have done
        so drift-check data can be reviewed before any behavior
        change is promoted."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_predictive_state()

    @app.post("/story/quest_pacing")
    async def story_quest_pacing_set(req: QuestPacingRequest):
        """Override the Phase 4b per-NPC quest pacing caps. Pass null
        for a field to leave it unchanged; pass a negative integer to
        clear an override and fall back to the module default."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.set_quest_pacing(
            max_unoffered=req.max_unoffered,
            cooldown_ticks=req.cooldown_ticks,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/story/quest_pacing")
    async def story_quest_pacing_get():
        """Return the effective Phase 4b quest pacing state: the two
        caps currently in force, raw overrides (null = using module
        default), and the per-NPC last-dispatch-tick map."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_quest_pacing()

    @app.post("/story/pause")
    async def story_pause():
        """Hold every future tick() call until /story/resume. Does
        not advance tick_count, so cooldowns don't tick down against
        real time during the pause (Phase 4c)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.pause_ticks()

    @app.post("/story/resume")
    async def story_resume():
        """Clear the explicit-pause flag (Phase 4c). Idempotent."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.resume_ticks()

    @app.get("/story/pause_state")
    async def story_pause_state():
        """Phase 4c pause state: explicit flag, budget config,
        trailing-window usage, and the next-tick hint the client
        would currently receive."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_pause_state()

    @app.post("/story/tick_budget")
    async def story_tick_budget(req: TickBudgetRequest):
        """Configure the rolling-window LLM-time cap (Phase 4c). Pass
        a negative value to clear the cap and run unconstrained — the
        pre-4c default."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.set_tick_budget(req.max_seconds_per_minute)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.post("/quests/refuse")
    async def quest_refuse(req: QuestRefuseRequest):
        """Phase 3a — player refuses a quest. Applies moral-weight-
        scaled trust hit, emits a refusal FactLedger entry, surfaces
        'previously refused' context on the giver, and schedules a
        decay-mode re-eligibility timer if the quest is tagged for
        decay. Permanent refusals stay refused until game-client
        intervention."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.process_refusal(
            quest_id=req.quest_id, npc_id=req.npc_id, reason=req.reason,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.post("/player/auto_refuse")
    async def player_auto_refuse(req: PlayerAutoRefuseRequest):
        """Phase 3a — player sets which quest intents auto-refuse.
        Requires the world's dev flag (director.quest_auto_refuse.enabled)
        or player_configurable=true. Empty list clears the filter."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.set_player_auto_refuse(req.intents)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/player/auto_refuse")
    async def player_auto_refuse_get():
        """Current auto-refuse config (dev flag + player intent set)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_player_auto_refuse()

    @app.post("/player/introduce")
    async def player_introduce(req: PlayerIntroduceRequest):
        """Phase 5a — player introduces themselves to an NPC. Flips
        met + recognized, merges name + titles into the NPC's
        known_as list, normalizes per-identity trust to max across
        the expanded set."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.introduce_player(
            to_npc=req.to_npc, name=req.name, titles=req.titles,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.post("/player/visible_feature")
    async def player_visible_feature(req: PlayerVisibleFeatureRequest):
        """Phase 5a — set a player-visible feature (cloak, bloodied
        hand). Phase 5b will auto-recognize NPCs against a
        feature→identity registry."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.set_player_visible_feature(req.feature)

    @app.post("/player/vouched_by")
    async def player_vouched_by(req: PlayerVouchedByRequest):
        """Phase 5a — voucher_npc introduces the player to to_npc;
        to_npc inherits voucher's known_as identities."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.vouch_player_to(
            voucher_npc=req.voucher_npc, to_npc=req.to_npc,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.post("/player/register_feature")
    async def player_register_feature(req: RegisterFeatureRequest):
        """Phase 5b — map a player-visible feature to an identity so
        future first-meetings auto-recognize the player under that
        identity."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.register_visible_feature(
            feature=req.feature, identity=req.identity,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/player/identity_state")
    async def player_identity_state():
        """Phase 5a — full view of per-NPC player_knowledge +
        identity trust state for client sync / debug."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_player_identity_state()

    @app.get("/player/reputation")
    async def player_reputation():
        """Phase 5c — aggregate player reputation across every
        identity: per-identity known_by + deeds, recognition totals,
        intent summary."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_player_reputation()

    @app.post("/story/npc_death")
    async def story_npc_death(req: NPCDeathRequest):
        """Queue a death dispatch for the given NPC. The next tick's
        lifecycle phase will actually mark the NPC deceased, propagate
        the death through active arcs, abort or transfer open quests
        (per transfers_quests_to), and emit a FactLedger entry for
        gossip propagation. Game-authoritative path — the Director
        never emits deaths on its own unless lifecycle autonomous
        mode is enabled (Phase 2c)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.queue_death_request(
            req.npc_id,
            cause=req.cause or "",
            transfers_quests_to=req.transfers_quests_to,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/story/graveyard")
    async def story_graveyard():
        """Return the full death history for this session. Each entry
        contains the death_tick, death_cause, inheritor, affected
        arcs, and cleaned quests. Also lists any death requests still
        pending in the queue (not yet processed by a lifecycle tick)."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_graveyard()

    @app.post("/story/npc_birth_request")
    async def story_npc_birth_request(req: NPCBirthRequest):
        """Queue a birth request for the specified zone. The next
        tick's lifecycle phase generates a template NPC profile, writes
        it to disk, and registers it at runtime. The game client can
        optionally specify a role from the zone's role_pool; if
        omitted, a random role is selected."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        result = engine.story_director.queue_birth_request(
            req.zone, role=req.role,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("reason", "bad_request"))
        return result

    @app.get("/story/population")
    async def story_population():
        """Return per-zone alive counts vs. targets. Useful for game
        UI 'world breathing' indicators or debug dashboards that track
        population stability over time."""
        engine = get_engine()
        if engine.story_director is None:
            raise HTTPException(status_code=503, detail="Story Director not initialized")
        return engine.story_director.get_population_state()

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": "0.1.0"}

    return app


def main():
    parser = argparse.ArgumentParser(description="NPC Engine — REST API Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", "-p", type=int, default=8000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    try:
        import uvicorn
    except ImportError:
        print("uvicorn not installed. Install with: pip install uvicorn")
        sys.exit(1)

    print(f"\n  Anima — Every NPC has a soul")
    print(f"  http://{args.host}:{args.port}")
    print(f"  Docs: http://{args.host}:{args.port}/docs\n")

    uvicorn.run("npc_engine.server:create_app", host=args.host, port=args.port, factory=True)


if __name__ == "__main__":
    main()
