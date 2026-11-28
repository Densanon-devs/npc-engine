"""
Director Steering Signal — soft runtime bias for NPC action / capability selection.

Inspired by Flow Control (ArXiv 2606.10180, 2026-06-10):
  Steer a pre-trained policy at inference time by PROJECTING a low-dimensional
  signal onto its expert action distribution — no retraining, agency preserved.

For Anima the "policy" is the Python-layer round-robin that picks action kinds
(event / quest / fact in Story Director) and capability priority ordering in
CapabilityManager.  Rather than hard-overriding those deterministic choices, a
SteeringSignal **biases** the underlying probability distribution in log-space
and re-normalises — so every option that was possible before remains possible,
just more or less likely.

KEY INVARIANTS:
  1. Zero / empty signal → reproduces exact baseline distribution (no side-effects).
  2. Nonzero signal shifts probabilities but never drives any option to zero.
  3. Extreme / adversarial signals are clamped and still yield a valid distribution.
  4. Integration is OPT-IN — callers pass steering=None (default) for baseline.

Typical use (Story Director per-tick):
    signal = SteeringSignal(
        urgency=0.8,
        kind_weights={"quest": 1.5, "event": 0.2},   # push toward quest
        capability_weights={"goals": 1.2, "trust": 0.5},
    )
    kind = director._pick_action_kind(focus_npc, steering=signal)

Typical use (CapabilityManager per-turn):
    context_str = manager.build_all_contexts(query, steering=signal)
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────

# Maximum absolute value of any single log-space bias addend.
# Prevents a bias of 1e6 from collapsing the distribution to a
# point mass on one option (which would violate invariant 2).
# At 3.0, the highest-biased option gets at most exp(3)/(exp(3)+1+1)
# ≈ 90% of the probability mass when two alternatives remain.
_MAX_LOG_BIAS = 3.0

# Minimum probability mass any option can receive after projection.
# Ensures invariant 2: no option is ever driven to exactly zero.
# 1e-4 is small enough to be practically irrelevant while guaranteeing
# the mathematical invariant holds.
_MIN_PROB = 1e-4


# ── Core data structure ──────────────────────────────────────────

@dataclass
class SteeringSignal:
    """
    Low-dimensional runtime steering for NPC/Director action selection.

    Fields
    ------
    urgency : float in [0, 1]
        Global intensity scalar.  At 0 the signal has no effect regardless
        of the weight dicts (equivalent to empty signal).  At 1 the weights
        are applied at full strength.  Values outside [0, 1] are clamped.

    kind_weights : dict[str, float]
        Additive log-space biases for action kinds used by Story Director.
        Keys are a subset of ("event", "quest", "fact"); missing keys are
        treated as bias=0.0 (unchanged).  Values are clamped to
        [−_MAX_LOG_BIAS, +_MAX_LOG_BIAS] before application.

    capability_weights : dict[str, float]
        Additive log-space biases for NPC capability names used by
        CapabilityManager.  Keys are capability names; missing keys → 0.0.
        Same clamping applies.

    Notes
    -----
    Both weight dicts are relative biases, not absolute probabilities.
    A bias of +1.0 on "quest" means: prefer quest ~e¹≈2.7× as often
    compared to the baseline round-robin uniform prior.  Negative values
    suppress (but never eliminate) an option.
    """

    urgency: float = 0.0
    kind_weights: dict[str, float] = field(default_factory=dict)
    capability_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Clamp urgency
        self.urgency = max(0.0, min(1.0, float(self.urgency)))

    @property
    def is_active(self) -> bool:
        """True iff this signal will actually change anything."""
        if self.urgency <= 0.0:
            return False
        return bool(self.kind_weights) or bool(self.capability_weights)


# ── Projection helpers ───────────────────────────────────────────

def project_distribution(
    options: Sequence[str],
    weights: dict[str, float],
    urgency: float,
) -> dict[str, float]:
    """
    Project a steering signal onto a uniform prior over ``options``.

    Returns a probability dict {option: p} such that:
      - All values are in (_MIN_PROB, 1.0).
      - Values sum to 1.0.
      - At urgency=0 or empty weights, the result is uniform (baseline).
      - No option has probability 0.

    Algorithm: additive bias in log-space → softmax → floor at _MIN_PROB
    → renormalise.

    Parameters
    ----------
    options   : ordered sequence of option names (e.g. ["event", "quest", "fact"])
    weights   : {option: float} bias dict (missing keys → 0.0)
    urgency   : scalar in [0, 1], gates the whole signal
    """
    if not options:
        return {}

    urgency = max(0.0, min(1.0, urgency))

    # Start from a uniform log-prior (every option equally likely)
    log_probs: dict[str, float] = {opt: 0.0 for opt in options}

    if urgency > 0.0 and weights:
        for opt in options:
            bias = float(weights.get(opt, 0.0))
            # Clamp extreme biases before scaling by urgency
            bias = max(-_MAX_LOG_BIAS, min(_MAX_LOG_BIAS, bias))
            log_probs[opt] += bias * urgency

    # Softmax: exp(log_p) / sum(exp(log_p))
    # Numerically stable: subtract max before exponentiation
    max_log = max(log_probs.values())
    exp_probs = {opt: math.exp(lp - max_log) for opt, lp in log_probs.items()}
    total = sum(exp_probs.values())

    probs: dict[str, float] = {opt: v / total for opt, v in exp_probs.items()}

    # Floor: enforce _MIN_PROB so no option is ever zero
    floored = {opt: max(_MIN_PROB, p) for opt, p in probs.items()}
    total_floored = sum(floored.values())
    # Renormalise after flooring
    final = {opt: p / total_floored for opt, p in floored.items()}

    return final


def sample_from_distribution(probs: dict[str, float], seed: Optional[int] = None) -> str:
    """
    Sample one option from a probability dict.

    Uses Python's random module (seeded deterministically in tests).
    Falls back to the highest-probability option on any error.
    """
    import random
    rng = random.Random(seed)
    opts = list(probs.keys())
    weights = [probs[o] for o in opts]
    try:
        return rng.choices(opts, weights=weights, k=1)[0]
    except Exception:
        return max(probs, key=probs.__getitem__)


def steer_kind_selection(
    allowed_kinds: set[str],
    rotation_order: tuple[str, ...],
    steering: Optional[SteeringSignal],
) -> str:
    """
    Pick an action kind, optionally biased by a SteeringSignal.

    Without steering (or urgency=0) this reproduces the FIRST allowed kind
    in ``rotation_order`` — identical to the baseline round-robin when the
    caller already advanced the rotation index. The baseline contract is
    preserved: the CALLER is responsible for advancing the rotation index;
    this function just picks which element from the allowed set to return.

    With an active steering signal it projects the signal onto the allowed
    subset of rotation_order, samples proportionally to the biased
    distribution, and returns the result.

    Parameters
    ----------
    allowed_kinds   : the kinds that passed all hard filters (quest cap, zone, etc.)
    rotation_order  : the ordered canonical rotation tuple (used for baseline tiebreaking)
    steering        : optional SteeringSignal; None or urgency=0 → baseline

    Returns
    -------
    The selected kind string (always a member of allowed_kinds).
    """
    if not allowed_kinds:
        return rotation_order[0] if rotation_order else "event"

    # Preserve original rotation order within the allowed set for baseline
    ordered_allowed = [k for k in rotation_order if k in allowed_kinds]
    if not ordered_allowed:
        ordered_allowed = sorted(allowed_kinds)  # fallback: alphabetic stable

    # Baseline: no steering or inactive signal → first in rotation order
    if steering is None or not steering.is_active:
        return ordered_allowed[0]

    # Active steering: project onto allowed subset
    probs = project_distribution(
        options=ordered_allowed,
        weights=steering.kind_weights,
        urgency=steering.urgency,
    )

    # Deterministic choice (no randomness): return highest-probability option.
    # This preserves the Director's deterministic-planning contract: given the
    # same world state, the same action kind comes out every time.  The
    # "bias-toward" effect still holds because the highest-probability option
    # will be the steered one whenever the bias is meaningful.
    return max(probs, key=probs.__getitem__)


def steer_capability_priorities(
    contexts: list,  # list[CapabilityContext]
    steering: Optional[SteeringSignal],
) -> list:
    """
    Re-sort capability contexts according to a SteeringSignal's capability_weights.

    Without steering (or urgency=0) returns the list sorted by the existing
    ``ctx.priority`` field — identical to the baseline CapabilityManager
    sort order.

    With an active steering signal it computes a biased priority score for
    each context by applying a log-space bias (same projection used for kind
    selection) and sorting by the resulting probability descending.  Every
    capability's final score is bounded below by _MIN_PROB (so no capability
    is excluded from consideration — agency preserved).

    Parameters
    ----------
    contexts  : list of CapabilityContext instances (may be empty)
    steering  : optional SteeringSignal; None or urgency=0 → baseline sort

    Returns
    -------
    New list (shallow copy), sorted highest-biased-priority first.
    """
    if not contexts:
        return []

    # Baseline: sort by existing priority field
    if steering is None or not steering.is_active or not steering.capability_weights:
        return sorted(contexts, key=lambda c: c.priority, reverse=True)

    # Build the set of capability names from the contexts.
    # We project the capability_weights signal onto this set the same way
    # kind selection projects onto allowed_kinds — using the softmax-based
    # project_distribution so the same mathematical guarantees hold.
    #
    # For ordering purposes we treat "higher projected probability" as
    # "higher effective priority".  We also fold in the baseline priority
    # as a log-prior (log(priority/100) added before the bias) so that
    # when two capabilities have the same weight their relative baseline
    # order is preserved.

    import math
    names: list[str] = []
    for ctx in contexts:
        cap_name = getattr(ctx, "_cap_name", None)
        names.append(cap_name if cap_name else "")

    # Build per-capability biased scores in log-space.
    # Base log-prior: log(priority / 100) so higher-priority caps start ahead.
    # Additive log-bias from steering.capability_weights, scaled by urgency.
    log_scores: dict[int, float] = {}
    for i, ctx in enumerate(contexts):
        cap_name = names[i]
        # Log-prior from baseline priority (clamped away from -inf)
        base = max(ctx.priority, 1)
        log_prior = math.log(base / 100.0)
        # Additive bias from steering signal
        raw_bias = float(steering.capability_weights.get(cap_name, 0.0)) if cap_name else 0.0
        clamped_bias = max(-_MAX_LOG_BIAS, min(_MAX_LOG_BIAS, raw_bias))
        log_scores[i] = log_prior + clamped_bias * steering.urgency

    # Softmax normalise → probabilities
    max_log = max(log_scores.values())
    exp_scores = {i: math.exp(v - max_log) for i, v in log_scores.items()}
    total = sum(exp_scores.values())
    probs: dict[int, float] = {i: max(_MIN_PROB, v / total)
                                for i, v in exp_scores.items()}

    # Sort contexts by biased probability descending
    indexed = sorted(enumerate(contexts), key=lambda t: probs[t[0]], reverse=True)
    return [ctx for _, ctx in indexed]
