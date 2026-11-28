"""set_mood on the managers PIE really builds. No model needed."""
from types import SimpleNamespace

from npc_engine.engine import NPCEngine, use_pinned_moods


def _engine(tmp_path):
    use_pinned_moods()
    from engine.npc_capabilities import CapabilityManager
    mgr = CapabilityManager(
        npc_id="noah",
        capability_configs={"emotional_state": {"enabled": True, "baseline_mood": "neutral", "volatility": 0.8}},
        state_dir=str(tmp_path),
    )
    eng = NPCEngine.__new__(NPCEngine)
    eng.pie = SimpleNamespace(capability_managers={"noah": mgr}, npc_knowledge=SimpleNamespace(get=lambda _: None))
    return eng, mgr


def test_set_mood_pins_on_a_pie_manager(tmp_path):
    eng, mgr = _engine(tmp_path)
    out = eng.set_mood("noah", "angry", intensity=0.8, pin_turns=2)
    assert out["new_mood"] == "angry"
    assert mgr.shared_state["emotional_state"]["mood"] == "angry"


def test_a_pinned_mood_resists_the_model_until_it_runs_out(tmp_path):
    eng, mgr = _engine(tmp_path)
    eng.set_mood("noah", "angry", intensity=0.8, pin_turns=2)
    emo = mgr.capabilities["emotional_state"]
    reply = '{"dialogue": "Lovely day.", "emotion": "happy"}'
    for _ in range(2):
        emo.process_response(reply, "hello", mgr.shared_state)
        assert emo.mood == "angry"
    emo.process_response(reply, "hello", mgr.shared_state)
    assert emo._pinned_turns == 0


def test_pie_builds_npc_engines_capabilities(tmp_path):
    """Trust with the hostility streak, and gossip, reach the managers PIE builds."""
    import yaml
    from pathlib import Path
    use_pinned_moods()
    from engine.npc_capabilities import CapabilityManager
    prof = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "data" / "worlds" / "port_blackwater"
                               / "npc_profiles" / "finn.yaml", encoding="utf-8"))
    mgr = CapabilityManager(npc_id="finn", capability_configs=prof["capabilities"], state_dir=str(tmp_path))
    assert "gossip" in mgr.capabilities
    trust = mgr.capabilities["trust"]
    assert type(trust).__module__ == "npc_engine.capabilities.trust"
    for line in ("You are useless.", "You fool.", "I hate you."):
        mgr.build_all_contexts(line)
        mgr.process_all_responses('{"dialogue": "Hm.", "emotion": "neutral"}', line)
    assert mgr.shared_state["trust"]["consecutive_negative"] == 3
