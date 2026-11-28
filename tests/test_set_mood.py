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
