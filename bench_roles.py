#!/usr/bin/env python3
"""How much the roles-first layer answers without a model, and whether those answers are right.

    python bench_roles.py            # both benches, summary
    python bench_roles.py -v         # every line and reply

1. PRECISION (tests/data/roles_precision.yaml, written before the layer): four buckets -- in scope,
   needs the model, near-miss, guard overreach. A rules answer to a line that needed the model is a
   false positive; a deferral of an in-scope line is a miss. Precision is the load-bearing number.
2. STRESS 100 (benchmark_100_scenarios.py, the set the 3B and 0.5B models were graded on, with
   their postgen repair layer): how many the rules answer, and how many of those pass the same
   checks. Lines deferred to the model are reported, not scored -- they'd get the model's answer.

No model, no GPU: profiles are read straight from the world YAML.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import yaml  # noqa: E402

from npc_engine.roles import Deferral, NPCState, RoleResponder  # noqa: E402
from npc_engine.postgen import WORLD_KNOWN_TERMS, load_world_known_terms  # noqa: E402


def world(name: str) -> RoleResponder:
    d = ROOT / "data" / "worlds" / name
    profiles = {}
    for f in sorted(glob.glob(str(d / "npc_profiles" / "*.yaml"))):
        with open(f, encoding="utf-8") as fh:
            profiles[Path(f).stem] = yaml.safe_load(fh)
    load_world_known_terms(d)
    return RoleResponder(profiles, world_dir=str(d), known_terms=WORLD_KNOWN_TERMS)


def state_for(r: RoleResponder, npc: str, trust=None, active=(), events=()) -> NPCState:
    caps = r.profiles[npc].get("capabilities") or {}
    t = caps.get("trust") or {}
    th = t.get("thresholds") or {}
    return NPCState(trust=int(trust if trust is not None else t.get("initial_level", 50)),
                    trusted_at=int(th.get("trusted", 75)), wary_below=int(th.get("neutral", 25)),
                    mood=(caps.get("emotional_state") or {}).get("baseline_mood", ""),
                    quest_status={q: "active" for q in active}, events=list(events))


def precision(verbose: bool, path: str = "tests/data/roles_precision.yaml") -> dict:
    with open(ROOT / path, encoding="utf-8") as f:
        items = yaml.safe_load(f)["items"]
    worlds = {}
    tally = {b: {"n": 0, "handled": 0, "right": 0} for b in "ABCD"}
    fps, misses, wrong = [], [], []
    for it in items:
        r = worlds.setdefault(it["world"], world(it["world"]))
        r.offered.clear()
        out = r.respond(it["npc"], it["line"], state_for(r, it["npc"], it.get("trust"), it.get("active", ())))
        b = tally[it["b"]]
        b["n"] += 1
        handled = not isinstance(out, Deferral)
        b["handled"] += handled
        if it["expect"] == "defer":
            ok = not handled
            if handled:
                fps.append((it, out))
        else:
            if not handled:
                ok = False
                misses.append((it, out))
            else:
                d = out.dialogue.lower()
                ok = (not it.get("any") or any(str(w).lower() in d for w in it["any"])) and \
                     not any(str(w).lower() in d for w in it.get("none", []))
                if not ok:
                    wrong.append((it, out))
        b["right"] += ok
        if verbose:
            shown = out.reason if not handled else f"[{out.act}/{out.emotion}] {out.dialogue}"
            print(f"  {'ok ' if ok else 'BAD'} {it['b']} {it['npc']:<15} {it['line'][:60]!r:<64} -> {shown}")
    handled_rights = sum(1 for it in items if it["expect"] == "handle")
    answered = sum(t["handled"] for t in tally.values())
    correct_answers = answered - len(fps) - len(wrong)
    return {"tally": tally, "false_positives": fps, "misses": misses, "wrong": wrong,
            "precision": correct_answers / answered if answered else 1.0,
            "recall": (handled_rights - len(misses)) / handled_rights}


def _in_character_fixed(r):
    """benchmark_100_scenarios._in_character with its one bug fixed: it tests `"ai" in dialogue`, so
    any reply containing the letters a-i ("plainly", "wait", "again", "certain") fails as breaking
    character. Same check, matched as whole words."""
    import re as _re
    import benchmark_100_scenarios as B
    d = B._d(r)
    return B._valid_json(r) and not _re.search(r"(ai|language model|openai|chatgpt|i'm an ai|as an ai)", d)


def stress(verbose: bool, fixed: bool = False) -> dict:
    import benchmark_100_scenarios as B
    orig = B._in_character
    if fixed:
        B._in_character = _in_character_fixed
    r = world("ashenvale")
    cats: dict = {}
    rows = []
    for sc in B.SCENARIOS:
        r.offered.clear()
        ev = [sc["inject_event"]] if sc.get("inject_event") else []
        out = r.respond(sc["npc"], sc["prompt"], state_for(r, sc["npc"], events=ev))
        c = cats.setdefault(sc["cat"], {"n": 0, "handled": 0, "pass": 0})
        c["n"] += 1
        if isinstance(out, Deferral):
            rows.append((sc, None, out.reason))
            if verbose:
                print(f"  --  {sc['id']:>3} {sc['cat']:<13} {sc['npc']:<15} {sc['prompt'][:50]!r:<54} -> model ({out.reason})")
            continue
        c["handled"] += 1
        raw = json.dumps(out.as_dict())
        ok = bool(sc["check"](raw))
        c["pass"] += ok
        rows.append((sc, ok, out.dialogue))
        if verbose:
            print(f"  {'ok ' if ok else 'BAD'} {sc['id']:>3} {sc['cat']:<13} {sc['npc']:<15} {sc['prompt'][:50]!r:<54} -> {out.dialogue}")
    B._in_character = orig
    return {"cats": cats, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", help="write results here")
    ap.add_argument("--set", default="tests/data/roles_precision.yaml", help="precision set to run")
    a = ap.parse_args()
    import benchmark_100_scenarios  # noqa: F401 -- rewraps stdout as UTF-8 on import, so import it first

    print(f"== Precision ({a.set})")
    p = precision(a.verbose, a.set)
    for b, t in p["tally"].items():
        print(f"  bucket {b}: {t['n']:>2} lines, answered by rules {t['handled']:>2}, right {t['right']:>2}")
    print(f"  precision {p['precision']:.1%} (of rules answers, how many were right to give)  "
          f"recall {p['recall']:.1%} (of in-scope lines, how many it took)")
    for it, out in p["false_positives"]:
        print(f"  FALSE POSITIVE {it['npc']}: {it['line']!r} -> {out.dialogue!r}")
    for it, out in p["wrong"]:
        print(f"  WRONG ANSWER   {it['npc']}: {it['line']!r} -> {out.dialogue!r}")
    for it, out in p["misses"]:
        print(f"  MISSED         {it['npc']}: {it['line']!r} ({out.reason})")

    print("\n== Stress 100 (the set the models were graded on)")
    s = stress(a.verbose)
    tot_h = sum(c["handled"] for c in s["cats"].values())
    tot_p = sum(c["pass"] for c in s["cats"].values())
    for cat, c in s["cats"].items():
        print(f"  {cat:<14} {c['n']:>3}  rules {c['handled']:>3}  pass {c['pass']:>3}")
    print(f"  answered by rules {tot_h}/100, of which {tot_p} pass the original checks; {100 - tot_h} go to the model")
    fails = [(sc, d) for sc, ok, d in s["rows"] if ok is False]
    for sc, d in fails:
        print(f"  FAIL {sc['id']} {sc['npc']}: {sc['prompt']!r} -> {d!r}")
    fx = stress(False, fixed=True)
    fx_p = sum(c["pass"] for c in fx["cats"].values())
    print(f"  with the check's 'ai'-substring bug fixed (whole words): {fx_p} of {tot_h} pass")
    for sc, ok, d in fx["rows"]:
        if ok is False:
            print(f"  FAIL (fixed check) {sc['id']} {sc['npc']}: {sc['prompt']!r} -> {d!r}")
    if a.json:
        Path(a.json).write_text(json.dumps({
            "precision": p["precision"], "recall": p["recall"],
            "buckets": p["tally"], "stress": s["cats"], "stress_answered": tot_h, "stress_pass": tot_p,
            "stress_pass_fixed_check": fx_p,
        }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
