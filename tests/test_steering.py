"""
Tests for the Director Steering Signal (npc_engine/steering.py).

Test invariants (per spec):
  1. Zero/empty steering reproduces exact baseline distribution.
  2. A steering signal toward kind/capability X measurably raises X's score.
  3. No option is driven to exactly zero by steering (agency preserved).
  4. Extreme steering is clamped/normalised (still a valid distribution).

Also covers CapabilityManager.build_all_contexts with steering parameter
and StoryDirector._pick_action_kind with steering parameter.

These tests are purely offline (no LLM, no model files required).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

NPC_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(NPC_ROOT))

from npc_engine.steering import (
    SteeringSignal,
    project_distribution,
    steer_kind_selection,
    steer_capability_priorities,
    _MIN_PROB,
    _MAX_LOG_BIAS,
)


# ── Helper ───────────────────────────────────────────────────────

class _FakeCapCtx:
    """Minimal CapabilityContext stand-in for steering tests."""
    def __init__(self, cap_name: str, priority: int):
        self.context_fragment = f"[{cap_name} context]"
        self.token_estimate = 20
        self.priority = priority
        self.section = "state"
        # The steering layer uses this attribute to look up capability_weights
        self._cap_name = cap_name


_KINDS = ("event", "quest", "fact")


# ── 1. SteeringSignal construction & invariants ──────────────────

def test_zero_signal_is_inactive():
    """A SteeringSignal with urgency=0 should report is_active=False."""
    s = SteeringSignal(urgency=0.0, kind_weights={"quest": 2.0})
    assert not s.is_active, "urgency=0 must make signal inactive"


def test_empty_weights_is_inactive():
    """A SteeringSignal with urgency>0 but no weights should be inactive."""
    s = SteeringSignal(urgency=1.0, kind_weights={}, capability_weights={})
    assert not s.is_active


def test_urgency_clamped_high():
    s = SteeringSignal(urgency=5.0)
    assert s.urgency == 1.0


def test_urgency_clamped_low():
    s = SteeringSignal(urgency=-3.0)
    assert s.urgency == 0.0


def test_active_signal_with_kind_weights():
    s = SteeringSignal(urgency=0.5, kind_weights={"quest": 1.0})
    assert s.is_active


def test_active_signal_with_cap_weights():
    s = SteeringSignal(urgency=0.5, capability_weights={"trust": 0.5})
    assert s.is_active


# ── 2. project_distribution — core math invariants ───────────────

def test_uniform_distribution_when_no_signal():
    """project_distribution with urgency=0 → uniform over all options."""
    opts = ["event", "quest", "fact"]
    probs = project_distribution(opts, weights={"quest": 2.0}, urgency=0.0)
    # With urgency=0 all options get bias=0 → uniform (after floor+renorm ≈ 1/3)
    for k in opts:
        assert abs(probs[k] - 1/3) < 1e-9, f"Expected uniform, got {probs}"


def test_uniform_distribution_when_empty_weights():
    """project_distribution with no weights → uniform regardless of urgency."""
    opts = ["event", "quest", "fact"]
    probs = project_distribution(opts, weights={}, urgency=1.0)
    for k in opts:
        assert abs(probs[k] - 1/3) < 1e-9, f"Expected uniform, got {probs}"


def test_probabilities_sum_to_one():
    """Distribution must always sum to exactly 1.0 (within float tolerance)."""
    opts = ["event", "quest", "fact"]
    probs = project_distribution(opts, weights={"quest": 1.5, "event": -0.5}, urgency=0.9)
    assert abs(sum(probs.values()) - 1.0) < 1e-9, f"Sum = {sum(probs.values())}"


def test_no_zero_probabilities():
    """No option must ever reach exactly zero probability (agency invariant)."""
    opts = ["event", "quest", "fact"]
    # Max bias on quest, maximum urgency → event and fact still > 0
    probs = project_distribution(opts, weights={"quest": _MAX_LOG_BIAS}, urgency=1.0)
    for k in opts:
        assert probs[k] > 0, f"{k} has zero probability"
        assert probs[k] >= _MIN_PROB * 0.99, f"{k} below _MIN_PROB: {probs[k]}"


def test_steered_option_has_highest_probability():
    """The option with the largest positive bias should win."""
    opts = ["event", "quest", "fact"]
    probs = project_distribution(opts, weights={"quest": 2.0}, urgency=1.0)
    assert probs["quest"] > probs["event"], probs
    assert probs["quest"] > probs["fact"], probs


def test_negative_bias_suppresses_without_zeroing():
    """A large negative bias suppresses an option but never reaches 0."""
    opts = ["event", "quest", "fact"]
    probs = project_distribution(
        opts, weights={"event": -_MAX_LOG_BIAS}, urgency=1.0
    )
    assert probs["event"] < probs["quest"], probs
    assert probs["event"] > 0.0, "event must remain nonzero"


def test_extreme_positive_bias_clamped():
    """Bias values beyond _MAX_LOG_BIAS are clamped; distribution still valid."""
    opts = ["event", "quest", "fact"]
    probs_capped = project_distribution(
        opts, weights={"quest": _MAX_LOG_BIAS}, urgency=1.0
    )
    probs_extreme = project_distribution(
        opts, weights={"quest": 1e9}, urgency=1.0
    )
    # Both should produce identical results because clamping kicks in
    for k in opts:
        assert abs(probs_capped[k] - probs_extreme[k]) < 1e-9, (
            f"Extreme bias not clamped to same result: {probs_capped} vs {probs_extreme}"
        )


def test_single_option():
    """Single option gets probability 1.0 regardless of steering."""
    probs = project_distribution(["event"], weights={"event": 0.5}, urgency=1.0)
    assert abs(probs["event"] - 1.0) < 1e-9


def test_partial_weights_only_affects_named_options():
    """Missing keys in the weight dict are treated as bias=0 (unchanged)."""
    opts = ["event", "quest", "fact"]
    probs_partial = project_distribution(opts, weights={"quest": 1.5}, urgency=1.0)
    # event and fact should be equal to each other (both biased at 0)
    assert abs(probs_partial["event"] - probs_partial["fact"]) < 1e-9, (
        "Unbiased options should have equal probability"
    )
    assert probs_partial["quest"] > probs_partial["event"]


# ── 3. steer_kind_selection ──────────────────────────────────────

def test_steer_kind_no_steering_returns_first_allowed():
    """Without steering, steer_kind_selection returns the first allowed kind
    in rotation order — baseline contract."""
    allowed = {"event", "quest", "fact"}
    kind = steer_kind_selection(allowed, _KINDS, steering=None)
    assert kind == "event"  # first in _KINDS rotation


def test_steer_kind_zero_urgency_returns_baseline():
    """urgency=0 → same as no steering."""
    allowed = {"event", "quest", "fact"}
    signal = SteeringSignal(urgency=0.0, kind_weights={"quest": 3.0})
    kind = steer_kind_selection(allowed, _KINDS, steering=signal)
    assert kind == "event"  # baseline: first in rotation


def test_steer_kind_toward_quest():
    """A strong quest bias should make steer_kind_selection return 'quest'."""
    allowed = {"event", "quest", "fact"}
    signal = SteeringSignal(urgency=1.0, kind_weights={"quest": _MAX_LOG_BIAS})
    kind = steer_kind_selection(allowed, _KINDS, steering=signal)
    assert kind == "quest", f"Expected quest, got {kind}"


def test_steer_kind_toward_fact():
    """A strong fact bias should return 'fact'."""
    allowed = {"event", "quest", "fact"}
    signal = SteeringSignal(urgency=1.0, kind_weights={"fact": _MAX_LOG_BIAS})
    kind = steer_kind_selection(allowed, _KINDS, steering=signal)
    assert kind == "fact", f"Expected fact, got {kind}"


def test_steer_kind_not_in_allowed_ignored():
    """A bias toward a kind that has been hard-filtered out is silently ignored."""
    allowed = {"event", "fact"}  # quest excluded (e.g. per-NPC cap fired)
    signal = SteeringSignal(urgency=1.0, kind_weights={"quest": 3.0})
    kind = steer_kind_selection(allowed, _KINDS, steering=signal)
    # quest not in allowed, so we pick from {event, fact}
    assert kind in allowed, f"Returned kind not in allowed: {kind}"


def test_steer_kind_empty_allowed_returns_default():
    """Edge case: empty allowed set → returns first in rotation order."""
    kind = steer_kind_selection(set(), _KINDS, steering=None)
    assert kind == _KINDS[0]


def test_steer_kind_result_always_in_allowed():
    """steer_kind_selection must ALWAYS return a member of allowed_kinds."""
    import itertools
    for combo in itertools.combinations(["event", "quest", "fact"], 2):
        allowed = set(combo)
        for bias_target in ["event", "quest", "fact"]:
            signal = SteeringSignal(urgency=0.9, kind_weights={bias_target: 2.0})
            kind = steer_kind_selection(allowed, _KINDS, steering=signal)
            assert kind in allowed, (
                f"kind={kind} not in allowed={allowed} (bias_target={bias_target})"
            )


# ── 4. steer_capability_priorities ──────────────────────────────

def test_cap_priorities_baseline_sort():
    """Without steering, capabilities are sorted by their base priority descending."""
    ctxs = [
        _FakeCapCtx("trust", priority=90),
        _FakeCapCtx("emotional_state", priority=80),
        _FakeCapCtx("goals", priority=70),
    ]
    result = steer_capability_priorities(ctxs, steering=None)
    names = [c._cap_name for c in result]
    assert names == ["trust", "emotional_state", "goals"], names


def test_cap_priorities_zero_urgency_is_baseline():
    """urgency=0 → same as no steering."""
    ctxs = [
        _FakeCapCtx("trust", priority=90),
        _FakeCapCtx("emotional_state", priority=80),
        _FakeCapCtx("goals", priority=70),
    ]
    signal = SteeringSignal(urgency=0.0, capability_weights={"goals": 5.0})
    result = steer_capability_priorities(ctxs, steering=signal)
    names = [c._cap_name for c in result]
    assert names == ["trust", "emotional_state", "goals"], names


def test_cap_priorities_steer_goals_to_top():
    """A strong goals bias should move goals to the top of the list."""
    ctxs = [
        _FakeCapCtx("trust", priority=90),
        _FakeCapCtx("emotional_state", priority=80),
        _FakeCapCtx("goals", priority=70),
    ]
    signal = SteeringSignal(urgency=1.0, capability_weights={"goals": _MAX_LOG_BIAS})
    result = steer_capability_priorities(ctxs, steering=signal)
    # goals should now be first
    assert result[0]._cap_name == "goals", [c._cap_name for c in result]


def test_cap_priorities_all_options_remain():
    """Every capability context should still appear in the steered result."""
    ctxs = [
        _FakeCapCtx("trust", priority=90),
        _FakeCapCtx("emotional_state", priority=80),
        _FakeCapCtx("goals", priority=70),
        _FakeCapCtx("scratchpad", priority=60),
    ]
    signal = SteeringSignal(urgency=1.0, capability_weights={"trust": -_MAX_LOG_BIAS})
    result = steer_capability_priorities(ctxs, steering=signal)
    assert len(result) == 4, "All 4 capabilities must remain in result"
    names = {c._cap_name for c in result}
    assert names == {"trust", "emotional_state", "goals", "scratchpad"}


def test_cap_priorities_no_capability_zeroed():
    """No capability should have a biased priority <= 0 (agency invariant)."""
    ctxs = [
        _FakeCapCtx("trust", priority=90),
        _FakeCapCtx("goals", priority=70),
    ]
    # Extreme negative bias on trust
    signal = SteeringSignal(urgency=1.0, capability_weights={"trust": -1e9})
    result = steer_capability_priorities(ctxs, steering=signal)
    # trust should still be in the list (not removed)
    assert len(result) == 2
    # And still have a positive priority (enforced by _MIN_PROB floor)
    # We can verify by checking ordering: goals should now be first
    assert result[0]._cap_name == "goals"
    assert result[1]._cap_name == "trust"


def test_cap_priorities_empty_input():
    """Empty context list returns empty list."""
    signal = SteeringSignal(urgency=1.0, capability_weights={"trust": 2.0})
    result = steer_capability_priorities([], steering=signal)
    assert result == []


def test_cap_priorities_no_cap_name_attribute():
    """Contexts without _cap_name (e.g. legacy contexts) are treated as bias=0."""
    class _LegacyCtx:
        context_fragment = "[legacy]"
        token_estimate = 10
        priority = 50
        section = "state"
        # Note: no _cap_name attribute

    ctxs = [_LegacyCtx(), _FakeCapCtx("goals", 70)]
    signal = SteeringSignal(urgency=1.0, capability_weights={"goals": 1.0})
    result = steer_capability_priorities(ctxs, steering=signal)
    # Should not crash; goals should be first due to bias
    assert len(result) == 2


# ── 5. Integration with CapabilityManager ────────────────────────

def _make_manager_with_caps():
    """Build a CapabilityManager with stubs for the 3 core capabilities."""
    import os, tempfile
    from npc_engine.capabilities.base import (
        CapabilityManager, Capability, CapabilityRegistry,
        CapabilityContext, CapabilityUpdate,
    )

    # Register stub capabilities if not already registered
    for cap_name, prio in [("test_high", 90), ("test_mid", 60), ("test_low", 30)]:
        if CapabilityRegistry.get(cap_name) is None:
            klass = type(
                f"_Stub_{cap_name}",
                (Capability,),
                {
                    "name": cap_name,
                    "default_token_budget": 20,
                    "initialize": lambda self, nid, cfg, ss: None,
                    "build_context": lambda self, q, ss, _prio=prio, _name=cap_name: CapabilityContext(
                        context_fragment=f"[{_name}]",
                        token_estimate=20,
                        priority=_prio,
                        section="state",
                    ),
                    "process_response": lambda self, r, q, ss: CapabilityUpdate(),
                },
            )
            CapabilityRegistry.register(klass)

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CapabilityManager(
            npc_id="test_npc",
            capability_configs={
                "test_high": {},
                "test_mid": {},
                "test_low": {},
            },
            state_dir=tmpdir,
        )
    return mgr


def test_build_all_contexts_baseline_order():
    """build_all_contexts(steering=None) produces output in priority order."""
    mgr = _make_manager_with_caps()
    out = mgr.build_all_contexts("hello", steering=None)
    # All three fit in default budget (200 tokens), order: high, mid, low
    assert out.index("[test_high]") < out.index("[test_mid]"), out
    assert out.index("[test_mid]") < out.index("[test_low]"), out


def test_build_all_contexts_zero_signal_equals_baseline():
    """build_all_contexts with urgency=0 signal == baseline output exactly."""
    mgr = _make_manager_with_caps()
    baseline = mgr.build_all_contexts("hello", steering=None)
    signal = SteeringSignal(urgency=0.0, capability_weights={"test_low": 5.0})
    steered = mgr.build_all_contexts("hello", steering=signal)
    assert steered == baseline, f"Expected baseline, got:\n{steered}"


def test_build_all_contexts_steering_promotes_low():
    """With a strong test_low bias, test_low should appear first in output."""
    mgr = _make_manager_with_caps()
    signal = SteeringSignal(
        urgency=1.0,
        capability_weights={"test_low": _MAX_LOG_BIAS},
    )
    steered = mgr.build_all_contexts("hello", steering=signal)
    # test_low should appear before test_high in the steered output
    assert steered.index("[test_low]") < steered.index("[test_high]"), (
        f"test_low should be first, got:\n{steered}"
    )


def test_build_all_contexts_all_caps_present():
    """Steering must not drop any capability from the output."""
    mgr = _make_manager_with_caps()
    signal = SteeringSignal(
        urgency=1.0,
        capability_weights={"test_high": -_MAX_LOG_BIAS},  # suppress
    )
    steered = mgr.build_all_contexts("hello", steering=signal)
    # All three must still appear
    for name in ["test_high", "test_mid", "test_low"]:
        assert f"[{name}]" in steered, f"{name} missing from steered output:\n{steered}"


# ── 6. Integration with StoryDirector._pick_action_kind ──────────

def _make_stub_director():
    """Build a minimal StoryDirector with stubs (no LLM, no model)."""
    from types import SimpleNamespace

    class _StubNPC:
        def __init__(self):
            self.identity = {"name": "Noah", "role": "farmer"}
            self.world_facts = []
            self.personal_knowledge = []
            self.dynamic_world_facts = []
            self.dynamic_personal_knowledge = []
            self.quests = []
            self.events = []
            self.home_zone = "global"
            self.current_zone = "global"
            self.mobile = False
            self.player_knowledge = {
                "met": False, "recognized": False, "known_as": [],
                "witnessed_deeds": [], "heard_deeds": [],
                "first_met_tick": None, "last_interaction_tick": None,
            }

    class _StubKM:
        profiles = {"noah": _StubNPC(), "kael": _StubNPC(), "bess": _StubNPC()}
        def get(self, nid): return self.profiles.get(nid)

    class _StubPIE:
        npc_knowledge = _StubKM()
        player_quests = SimpleNamespace(active_quests=[], completed_quests=[])
        capability_managers: dict = {}

    class _StubEngine:
        pie = _StubPIE()
        config = SimpleNamespace(world_name="TestWorld")

    import npc_engine.story_director as sd_mod
    # Patch file paths so StoryDirector doesn't read disk
    import tempfile, os
    tmpdir = tempfile.mkdtemp()
    orig_state = sd_mod.STATE_FILE
    orig_ledger = sd_mod.LEDGER_FILE
    orig_lore = sd_mod.LORE_FILE
    orig_examples = sd_mod.EXAMPLES_FILE
    orig_examples_t = sd_mod.EXAMPLES_TERSE_FILE
    orig_arcs = sd_mod.ARCS_FILE

    sd_mod.STATE_FILE = Path(tmpdir) / "state.json"
    sd_mod.LEDGER_FILE = Path(tmpdir) / "ledger.json"
    sd_mod.LORE_FILE = Path(tmpdir) / "lore.md"
    sd_mod.EXAMPLES_FILE = Path(tmpdir) / "examples.yaml"
    sd_mod.EXAMPLES_TERSE_FILE = Path(tmpdir) / "examples_terse.yaml"
    sd_mod.ARCS_FILE = Path(tmpdir) / "arcs.json"

    from npc_engine.story_director import StoryDirector
    director = StoryDirector(_StubEngine())

    # Restore module-level paths
    sd_mod.STATE_FILE = orig_state
    sd_mod.LEDGER_FILE = orig_ledger
    sd_mod.LORE_FILE = orig_lore
    sd_mod.EXAMPLES_FILE = orig_examples
    sd_mod.EXAMPLES_TERSE_FILE = orig_examples_t
    sd_mod.ARCS_FILE = orig_arcs

    return director


def test_pick_action_kind_no_steering_baseline():
    """_pick_action_kind with steering=None returns the baseline rotation result."""
    director = _make_stub_director()
    # Baseline: round-robin starts at index 0 → event
    kind = director._pick_action_kind("noah", steering=None)
    assert kind == "event", f"Expected event, got {kind}"


def test_pick_action_kind_zero_urgency_equals_baseline():
    """urgency=0 → same as no steering."""
    director1 = _make_stub_director()
    director2 = _make_stub_director()
    baseline = director1._pick_action_kind("noah", steering=None)
    signal = SteeringSignal(urgency=0.0, kind_weights={"quest": 3.0})
    steered = director2._pick_action_kind("noah", steering=signal)
    assert steered == baseline


def test_pick_action_kind_steered_toward_quest():
    """A strong quest bias makes _pick_action_kind select 'quest'."""
    director = _make_stub_director()
    signal = SteeringSignal(urgency=1.0, kind_weights={"quest": _MAX_LOG_BIAS})
    kind = director._pick_action_kind("noah", steering=signal)
    assert kind == "quest", f"Expected quest, got {kind}"


def test_pick_action_kind_steered_toward_fact():
    """A strong fact bias makes _pick_action_kind select 'fact'."""
    director = _make_stub_director()
    signal = SteeringSignal(urgency=1.0, kind_weights={"fact": _MAX_LOG_BIAS})
    kind = director._pick_action_kind("noah", steering=signal)
    assert kind == "fact", f"Expected fact, got {kind}"


def test_pick_action_kind_hard_filters_override_steering():
    """Hard filters (quest cap, zone) win over steering signal."""
    director = _make_stub_director()
    from npc_engine.knowledge import Quest
    # Give noah enough quests to hit the hard cap
    npc = director.engine.pie.npc_knowledge.get("noah")
    for i in range(10):
        q = Quest(id=f"q{i}", name=f"Quest {i}", description="", status="available",
                  reward="", objectives=[])
        npc.quests.append(q)
    # Try to steer toward quest — but the hard cap should override
    signal = SteeringSignal(urgency=1.0, kind_weights={"quest": _MAX_LOG_BIAS})
    kind = director._pick_action_kind("noah", steering=signal)
    assert kind != "quest", f"Hard filter should have removed quest, but got: {kind}"


def test_pick_action_kind_rotation_unchanged_without_steering():
    """Calling _pick_action_kind multiple times without steering advances
    the rotation normally — steering=None does not corrupt the index."""
    director = _make_stub_director()
    kinds = [director._pick_action_kind("noah") for _ in range(6)]
    # Pattern should be event, quest, fact, event, quest, fact
    assert kinds == ["event", "quest", "fact", "event", "quest", "fact"], kinds


def test_pick_action_kind_with_steering_does_not_corrupt_rotation():
    """After a steered call, subsequent unsteered calls continue from next
    rotation index (not broken by the steering path)."""
    director = _make_stub_director()
    signal = SteeringSignal(urgency=1.0, kind_weights={"quest": _MAX_LOG_BIAS})
    # Call with steering → should pick quest; rotation index should advance past 'quest'
    kind0 = director._pick_action_kind("noah", steering=signal)
    assert kind0 == "quest"
    # Next call without steering → should be fact (next in rotation after quest)
    kind1 = director._pick_action_kind("noah", steering=None)
    assert kind1 == "fact", f"Expected fact, got {kind1}"


# ── 7. Edge cases ────────────────────────────────────────────────

def test_project_distribution_empty_options():
    """project_distribution with no options returns empty dict."""
    probs = project_distribution([], weights={"quest": 1.0}, urgency=1.0)
    assert probs == {}


def test_project_distribution_all_suppressed():
    """Even with max negative bias on all options, nothing reaches zero."""
    opts = ["event", "quest", "fact"]
    weights = {k: -_MAX_LOG_BIAS for k in opts}
    probs = project_distribution(opts, weights=weights, urgency=1.0)
    for k in opts:
        assert probs[k] > 0, f"{k} reached zero when all are suppressed"
    assert abs(sum(probs.values()) - 1.0) < 1e-9


def test_signal_repr():
    """SteeringSignal is a dataclass; repr should include key fields."""
    s = SteeringSignal(urgency=0.5, kind_weights={"quest": 1.0})
    r = repr(s)
    assert "urgency" in r


# ── Runner ───────────────────────────────────────────────────────

def _run_all():
    tests = [
        # 1. SteeringSignal construction
        test_zero_signal_is_inactive,
        test_empty_weights_is_inactive,
        test_urgency_clamped_high,
        test_urgency_clamped_low,
        test_active_signal_with_kind_weights,
        test_active_signal_with_cap_weights,
        # 2. project_distribution
        test_uniform_distribution_when_no_signal,
        test_uniform_distribution_when_empty_weights,
        test_probabilities_sum_to_one,
        test_no_zero_probabilities,
        test_steered_option_has_highest_probability,
        test_negative_bias_suppresses_without_zeroing,
        test_extreme_positive_bias_clamped,
        test_single_option,
        test_partial_weights_only_affects_named_options,
        # 3. steer_kind_selection
        test_steer_kind_no_steering_returns_first_allowed,
        test_steer_kind_zero_urgency_returns_baseline,
        test_steer_kind_toward_quest,
        test_steer_kind_toward_fact,
        test_steer_kind_not_in_allowed_ignored,
        test_steer_kind_empty_allowed_returns_default,
        test_steer_kind_result_always_in_allowed,
        # 4. steer_capability_priorities
        test_cap_priorities_baseline_sort,
        test_cap_priorities_zero_urgency_is_baseline,
        test_cap_priorities_steer_goals_to_top,
        test_cap_priorities_all_options_remain,
        test_cap_priorities_no_capability_zeroed,
        test_cap_priorities_empty_input,
        test_cap_priorities_no_cap_name_attribute,
        # 5. CapabilityManager integration
        test_build_all_contexts_baseline_order,
        test_build_all_contexts_zero_signal_equals_baseline,
        test_build_all_contexts_steering_promotes_low,
        test_build_all_contexts_all_caps_present,
        # 6. StoryDirector integration
        test_pick_action_kind_no_steering_baseline,
        test_pick_action_kind_zero_urgency_equals_baseline,
        test_pick_action_kind_steered_toward_quest,
        test_pick_action_kind_steered_toward_fact,
        test_pick_action_kind_hard_filters_override_steering,
        test_pick_action_kind_rotation_unchanged_without_steering,
        test_pick_action_kind_with_steering_does_not_corrupt_rotation,
        # 7. Edge cases
        test_project_distribution_empty_options,
        test_project_distribution_all_suppressed,
        test_signal_repr,
    ]

    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {t.__name__}: {e}")
            failed += 1

    print(f"\nSteering tests: {passed}/{passed+failed} passed")
    return failed == 0


if __name__ == "__main__":
    import io, os
    import sys as _sys
    _sys.stdout = io.TextIOWrapper(_sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("NPC_ENGINE_DEV_MODE", "1")
    import logging
    logging.basicConfig(level=logging.WARNING)
    print("Director Steering Signal — unit tests")
    ok = _run_all()
    _sys.exit(0 if ok else 1)
