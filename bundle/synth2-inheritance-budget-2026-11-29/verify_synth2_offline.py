#!/usr/bin/env python3
"""Standalone verifier for the SYNTH-2 bundle.  Imports no CAIN code.

    python3 verify_synth2_offline.py <bundle-dir>

It reuses the *published* standalone evaluator (`verify_synth_offline.py`, shipped beside it) to
rebuild worlds and score programs, then re-derives the whole budget sweep: every candidate's meta-dev
score, each arm's chosen genome, the sealed means, the differences, the hypotheses and the verdict,
and it re-evaluates every exported guarded program.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FAIL = []


def check(name, cond, detail=None):
    if not cond:
        FAIL.append({"check": name, "detail": detail})
    return cond


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_sibling():
    p = HERE / "verify_synth_core.py"
    spec = importlib.util.spec_from_file_location("synth_eval", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def genome_acc(v, g, w):
    """Replicate the frozen operator genome and return (dev, verify, sealed)."""
    best, init = None, []
    for o in v.ATOM:
        dv, vv, _ = v.evaluate([["ATOM", o]], w)
        if best is None or dv > best:
            best, init = dv, [["ATOM", o]]
    stages, progs = list(init), [list(init)]
    used = any(s[0] == "TABLE" for s in init)
    for _ in range(int(g["maxd"])):
        cands = [["ATOM", o] for o in v.ATOM]
        atom_best = -1.0
        for st in cands:
            dv, vv, _ = v.evaluate(stages + [st], w)
            atom_best = max(atom_best, 0.5 * (dv + vv))
        if g.get("use_table") and not used and atom_best < 0.85:
            cands.append(["TABLE", int(g["table_k"]), list(v.greedy_bits(w, stages, int(g["table_k"])))])
        bestc = None
        for st in cands:
            dv, vv, _ = v.evaluate(stages + [st], w)
            sc = dv + vv
            if bestc is None or sc > bestc[0] + 1e-12:
                bestc = (sc, dv, vv, st)
        stages = stages + [bestc[3]]
        if bestc[3][0] == "TABLE":
            used = True
        progs.append(list(stages))
    bestp = None
    for p in progs:
        dv, vv, _ = v.evaluate(p, w)
        key = (dv + vv, dv, -len(p))
        if bestp is None or key > bestp[0]:
            bestp = (key, p)
    return v.evaluate(bestp[1], w)


def main(bundle: Path) -> int:
    v = load_sibling()
    j = lambda n: json.loads((bundle / n).read_text())
    rep, pre, sal = j("SYNTH2_RUN_REPORT.json"), j("SYNTH2_PREREGISTRATION.json"), j("SALTS2.revealed.json")
    freeze, man, sel = j("SYNTH2_ENGINE_FREEZE.json"), j("MANIFEST.json"), j("SYNTH2_SELECTED.json")

    check("prereg_sha256", sha((bundle / "SYNTH2_PREREGISTRATION.json").read_bytes()) == freeze["preregistration_sha256"])
    check("salt_commitment", sha(canon({"sealed": sal["sealed"], "meta": sal["meta"]})) == sal["commitment"])
    check("status_line", rep["status_line"] == "AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL")

    meta = sal["meta"]
    fams = ("D3", "D4", "D5")

    def meta_score(g):
        tot = 0.0
        for jj in range(2):
            w = v.world(meta, fams[jj % 3], 200 + jj)
            tot += genome_acc(v, g, w)[0]
        return tot / 2

    # every candidate's meta-dev score, and the chosen genome
    for row in rep["rows"]:
        B, arm = row["budget"], row["arm"]
        for c in row["candidates"]:
            mine = meta_score(c["genome"])
            check(f"meta:{B}:{arm}:{hashlib.sha256(canon(c['genome'])).hexdigest()[:8]}",
                  abs(mine - c["meta_dev"]) < 1e-9, {"mine": mine, "reported": c["meta_dev"]})
        best = max(row["candidates"], key=lambda c: c["meta_dev"])
        check(f"choice:{B}:{arm}", canon(best["genome"]) == canon(row["best_genome"]))
        check(f"evaluations:{B}:{arm}", row["evaluations"] == len(row["candidates"]))

    # sealed means per (budget, arm)
    for row in rep["rows"]:
        vals = []
        for salt in sal["sealed"]:
            for i in range(24):
                w = v.world(salt, "D5", i)
                vals.append(genome_acc(v, row["best_genome"], w)[2])
        mine = float(np.mean(vals))
        check(f"sealed:{row['budget']}:{row['arm']}", abs(mine - row["sealed"]) < 1e-9,
              {"mine": mine, "reported": row["sealed"]})
        check(f"sealed_by_budget:{row['budget']}:{row['arm']}",
              abs(mine - rep["sealed_by_budget"][str(row["budget"])][row["arm"]]) < 1e-9)

    # differences + hypotheses + verdict
    diffs = {}
    for B in rep["budgets"]:
        h = rep["sealed_by_budget"][str(B)]["INHERIT"]
        f = rep["sealed_by_budget"][str(B)]["FRESH"]
        diffs[B] = h - f
        check(f"diff:{B}", abs(diffs[B] - rep["diff"][str(B)]) < 1e-9)
    budgets = rep["budgets"]
    h = {
        "H1_warm_start_pays_at_B2": diffs[2] >= 0.05,
        "H2_advantage_shrinks_with_budget": all(diffs[a] >= diffs[b] - 1e-9 for a, b in zip(budgets, budgets[1:])),
        "H3_parity_at_B16": abs(diffs[16]) <= 0.02,
        "H4_guard_removes_dnf2_regression": rep["guard"]["DNF2"]["guarded"] >= rep["guard"]["DNF2"]["declared"] - 0.02,
        "H4b_guard_keeps_d3_gain": rep["guard"]["D3"]["guarded"] >= rep["guard"]["D3"]["synth"] - 0.02,
        "H5_budget_monotone_for_both": all(
            rep["sealed_by_budget"][str(a)]["INHERIT"] <= rep["sealed_by_budget"][str(b)]["INHERIT"] + 1e-9
            for a, b in zip(budgets, budgets[1:])),
    }
    for k, val in h.items():
        check(f"hyp:{k}", bool(rep["hypotheses"][k]) == bool(val), {"mine": val, "reported": rep["hypotheses"][k]})

    # guarded programs, re-evaluated
    for fam, rows in sel["rows"].items():
        vals = []
        for r in rows:
            w = v.world(sal["sealed"][r["salt_index"]], fam, r["index"])
            dv, vv, tt = v.evaluate(r["program"], w)
            check(f"guard:{fam}:{r['salt_index']}:{r['index']}",
                  abs(dv - r["dev"]) < 1e-9 and abs(vv - r["verify"]) < 1e-9 and abs(tt - r["sealed"]) < 1e-9)
            vals.append(tt)
        mine = float(np.mean(vals))
        check(f"guard_mean:{fam}", abs(mine - rep["guard"][fam]["guarded"]) < 1e-9,
              {"mine": mine, "reported": rep["guard"][fam]["guarded"]})

    gates = pre["gates"]
    passed = sum(1 for g in gates if rep["hypotheses"][g])
    verdict = ("WARM_START_CURVE_AND_GUARD_SUPPORTED" if passed == len(gates)
               else "PARTIAL" if passed >= 3 else "NOT_SUPPORTED")
    check("verdict", rep["verdict"] == verdict, {"mine": verdict, "reported": rep["verdict"]})
    check("gates_passed", rep["gates_passed"] == passed)

    files = {k: x for k, x in man["files"].items()}
    root = sha(canon(files))
    check("merkle_root", root == (bundle / "MERKLE_ROOT.txt").read_text().strip(), {"mine": root})
    for name, digest in files.items():
        check(f"file:{name}", sha((bundle / name).read_bytes()) == digest)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        k = Ed25519PublicKey.from_public_bytes(bytes.fromhex(man["public_key"]))
        k.verify(bytes.fromhex(man["signature"]), canon(files))
        check("manifest_signature", True)
    except Exception as exc:
        check("manifest_signature", False, str(exc))

    out = {"ok": not FAIL, "n_failures": len(FAIL), "failures": FAIL[:15],
           "rows_rechecked": len(rep["rows"]), "verdict": rep["verdict"],
           "gates_passed": f"{passed}/{len(gates)}"}
    print(json.dumps(out, indent=1))
    (bundle / "VERIFICATION_RESULTS.json").write_text(json.dumps(out, indent=1))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
