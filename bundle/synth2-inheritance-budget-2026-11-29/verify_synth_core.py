#!/usr/bin/env python3
"""Standalone verifier for the SYNTH-1 bundle.  Imports no CAIN code.

    python3 verify_synth_offline.py <bundle-dir>

Re-derives the campaign from the revealed salts: rebuilds every world, re-fits every reported
program (atoms and tables), recomputes dev / verify / sealed, every family mean, every hypothesis
and the verdict, then checks the signed manifest and the Merkle root.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import statistics
import sys
from pathlib import Path

import numpy as np

D = 8
TRIPLES = list(itertools.combinations(range(D), 3))
MASKS = np.arange(1, 2 ** D, dtype=np.int32)
BITS = ((MASKS[:, None] >> np.arange(D)[None, :]) & 1).astype(np.uint8)
ATOM = ("LINEAR", "TREE2", "TT3", "PARITY3", "WALSH")
N_TRAIN, N_DEV, N_VERIFY, N_TEST = 120, 56, 32, 48
FAIL = []


def check(name, cond, detail=None):
    if not cond:
        FAIL.append({"check": name, "detail": detail})
    return cond


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _seed(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "big")


def _par(bits, X):
    return (X[:, list(bits)].sum(axis=1) & 1).astype(np.int8)


def truth(fam, rng):
    def pick(k, ex=()):
        pool = [b for b in range(D) if b not in set(ex)]
        return tuple(sorted(int(b) for b in rng.choice(pool, size=k, replace=False).tolist()))
    if fam == "PARITY3":
        b = pick(3); return lambda X: _par(b, X)
    if fam == "P5":
        b = pick(5); return lambda X: _par(b, X)
    if fam == "DNF2":
        f = pick(4); return lambda X: (((X[:, f[0]] & X[:, f[1]]) | (X[:, f[2]] & X[:, f[3]])).astype(np.int8))
    if fam == "D3":
        p = pick(3); q = pick(4, p)
        return lambda X: (_par(p, X) ^ ((X[:, q[0]] & X[:, q[1]]) ^ (X[:, q[2]] & X[:, q[3]]))).astype(np.int8)
    if fam == "D4":
        p = pick(3); q = pick(4, p); a = pick(3)
        return lambda X: (_par(p, X) ^ ((X[:, q[0]] & X[:, q[1]]) ^ (X[:, q[2]] & X[:, q[3]]))
                          ^ ((X[:, a[0]] & X[:, a[1]]) & X[:, a[2]])).astype(np.int8)
    if fam == "D5":
        p = pick(3); q = pick(5, p)
        return lambda X: (_par(p, X) ^ ((X[:, q[0]] & X[:, q[1]]) ^ (X[:, q[2]] & X[:, q[3]]))
                          ^ X[:, q[4]]).astype(np.int8)
    if fam in ("XFER", "MTEST"):
        p = pick(4 if fam == "XFER" else 3); q = pick(4, p)
        return lambda X: (_par(p, X) ^ ((X[:, q[0]] & X[:, q[1]]) ^ (X[:, q[2]] & X[:, q[3]]))).astype(np.int8)
    raise ValueError(fam)


def world(salt, fam, i):
    fn = truth(fam, np.random.default_rng(_seed(salt, "truth", fam, i)))
    r = np.random.default_rng(_seed(salt, "rows", fam, i))
    perm = r.permutation(256)
    X = np.array([[(int(v) >> b) & 1 for b in range(D)] for v in perm], dtype=np.uint8)
    y = fn(X)
    a, b, c = N_TRAIN, N_TRAIN + N_DEV, N_TRAIN + N_DEV + N_VERIFY
    h = hashlib.sha256()
    for arr in (X[:a], y[:a], X[a:b], y[a:b], X[b:c], y[b:c], X[c:], y[c:]):
        h.update(np.ascontiguousarray(arr).tobytes())
    return {"Xtr": X[:a], "ytr": y[:a], "Xdv": X[a:b], "ydv": y[a:b],
            "Xv": X[b:c], "yv": y[b:c], "Xte": X[c:], "yte": y[c:], "data_sha": h.hexdigest()}


def fit_linear(X, y):
    XX = np.concatenate([2.0 * X - 1, np.ones((len(X), 1))], axis=1)
    Y = y.astype(float); w = np.zeros(XX.shape[1])
    for _ in range(8):
        p = 1 / (1 + np.exp(-np.clip(XX @ w, -30, 30)))
        W = p * (1 - p) + 1e-6
        H = XX.T @ (XX * W[:, None]) + 0.05 * np.eye(XX.shape[1])
        w -= np.linalg.solve(H, XX.T @ (p - Y) + 0.05 * w)
    return w


def fit_tree2(X, y):
    best = None
    for a in range(D):
        for b in range(D):
            if a == b:
                continue
            idx = X[:, a] * 2 + X[:, b]; tab = np.zeros(4, np.int8)
            for c in range(4):
                m = idx == c; tab[c] = 1 if (m.sum() and y[m].mean() > 0.5) else 0
            ac = float(np.mean(tab[idx] == y))
            if best is None or ac > best[0] + 1e-12:
                best = (ac, a, b, tab)
    return (best[1], best[2], best[3])


def fit_tt3(X, y):
    best, ba, bt = None, -1.0, None
    for b in TRIPLES:
        idx = X[:, b[0]] * 4 + X[:, b[1]] * 2 + X[:, b[2]]; tab = np.zeros(8, np.int8)
        for pat in range(8):
            m = idx == pat; tab[pat] = 1 if (m.sum() and y[m].mean() > 0.5) else 0
        ac = float(np.mean(tab[idx] == y))
        if ac > ba:
            best, ba, bt = b, ac, tab
    return (best, bt)


def fit_atom(op, X, y):
    if op == "LINEAR":
        w = fit_linear(X, y)
        return ("LINEAR", w)
    if op == "TREE2":
        return ("TREE2", fit_tree2(X, y))
    if op == "TT3":
        return ("TT3", fit_tt3(X, y))
    if op == "PARITY3":
        return ("PARITY3", tuple(max(TRIPLES, key=lambda b: (float(np.mean((X[:, list(b)].sum(axis=1) & 1) == y)), [-v for v in b]))))
    if op == "WALSH":
        s = 1.0 - 2.0 * y.astype(np.float64)
        c = (s @ ((-1.0) ** (X.astype(np.uint8) @ BITS.T))) / len(X)
        j = int(np.argmax(np.abs(c)))
        return ("WALSH", tuple(i for i in range(D) if (int(MASKS[j]) >> i) & 1))
    raise ValueError(op)


def pred_atom(m, X):
    op, mm = m
    if op == "LINEAR":
        return ((np.concatenate([2.0 * X - 1, np.ones((len(X), 1))], axis=1) @ mm) > 0).astype(np.int8)
    if op == "TREE2":
        a, b, t = mm; return t[X[:, a] * 2 + X[:, b]].astype(np.int8)
    if op == "TT3":
        b, t = mm; return t[X[:, b[0]] * 4 + X[:, b[1]] * 2 + X[:, b[2]]].astype(np.int8)
    return _par(mm, X)


def table_model(bits, X, res):
    idx = np.zeros(len(X), np.int32)
    for b in bits:
        idx = idx * 2 + X[:, b]
    tab = np.zeros(2 ** len(bits), np.int8)
    for pat in range(2 ** len(bits)):
        m = idx == pat; tab[pat] = 1 if (m.sum() and res[m].mean() > 0.5) else 0
    return (tuple(bits), tab)


def apply_stage(m, st, X):
    if st[0] == "ATOM":
        return pred_atom(m, X)
    bits, tab = m; idx = np.zeros(len(X), np.int32)
    for b in bits:
        idx = idx * 2 + X[:, b]
    return tab[idx].astype(np.int8)


def evaluate(program, w):
    ptr = np.zeros(len(w["Xtr"]), np.int8); pdv = np.zeros(len(w["Xdv"]), np.int8)
    pv = np.zeros(len(w["Xv"]), np.int8); pte = np.zeros(len(w["Xte"]), np.int8)
    for st in program:
        res = (w["ytr"] ^ ptr).astype(np.int8)
        if st[0] == "ATOM":
            m = fit_atom(st[1], w["Xtr"], res)
        else:
            m = table_model(tuple(st[2]), w["Xtr"], res)
        ptr = (ptr ^ apply_stage(m, st, w["Xtr"])).astype(np.int8)
        pdv = (pdv ^ apply_stage(m, st, w["Xdv"])).astype(np.int8)
        pv = (pv ^ apply_stage(m, st, w["Xv"])).astype(np.int8)
        pte = (pte ^ apply_stage(m, st, w["Xte"])).astype(np.int8)
    return (float(np.mean(pdv == w["ydv"])), float(np.mean(pv == w["yv"])),
            float(np.mean(pte == w["yte"])))


def greedy_bits(w, stages, k):
    ptr = np.zeros(len(w["Xtr"]), np.int8)
    for st in stages:
        res = (w["ytr"] ^ ptr).astype(np.int8)
        if st[0] == "ATOM":
            m = fit_atom(st[1], w["Xtr"], res)
        else:
            m = table_model(tuple(st[2]), w["Xtr"], res)
        ptr = (ptr ^ apply_stage(m, st, w["Xtr"])).astype(np.int8)
    res = (w["ytr"] ^ ptr).astype(np.int8)
    sel = []
    for _ in range(k):
        cand = None
        for f in range(D):
            if f in sel:
                continue
            bits = sel + [f]
            idx = np.zeros(len(res), np.int32)
            for b in bits:
                idx = idx * 2 + w["Xtr"][:, b]
            tab = np.zeros(2 ** len(bits), np.int8)
            for pat in range(2 ** len(bits)):
                m = idx == pat
                tab[pat] = 1 if (m.sum() and res[m].mean() > 0.5) else 0
            ac = float(np.mean(tab[idx] == res))
            if cand is None or ac > cand[0] + 1e-12:
                cand = (ac, f)
        sel.append(cand[1])
    return tuple(sel)


def run_genome(g, w):
    """Replicate the frozen operator genome: best init atom, peel to maxd, select by (dev+verify, dev, -depth)."""
    best, init = None, []
    for o in ATOM:
        dv, vv, _ = evaluate([["ATOM", o]], w)
        if best is None or dv > best:
            best, init = dv, [["ATOM", o]]
    stages, progs, used = list(init), [list(init)], any(s[0] == "TABLE" for s in init)
    for _ in range(int(g["maxd"])):
        cands = [["ATOM", o] for o in ATOM]
        atom_best = -1.0
        for st in cands:
            dv, vv, _ = evaluate(stages + [st], w)
            atom_best = max(atom_best, 0.5 * (dv + vv))
        if g.get("use_table") and not used and atom_best < 0.85:
            cands.append(["TABLE", int(g["table_k"]), list(greedy_bits(w, stages, int(g["table_k"])))])
        bestc = None
        for st in cands:
            dv, vv, _ = evaluate(stages + [st], w)
            sc = dv + vv
            if bestc is None or sc > bestc[0] + 1e-12:
                bestc = (sc, dv, vv, st)
        stages = stages + [bestc[3]]
        if bestc[3][0] == "TABLE":
            used = True
        progs.append(list(stages))
    bestp = None
    for p in progs:
        dv, vv, _ = evaluate(p, w)
        key = (dv + vv, dv, -len(p))
        if bestp is None or key > bestp[0]:
            bestp = (key, p)
    return evaluate(bestp[1], w)[2]


def main(bundle: Path):
    j = lambda n: json.loads((bundle / n).read_text())
    rep, rows = j("SYNTH_RUN_REPORT.json"), j("SYNTH_ROWS.json")
    pre, sal, pub = j("SYNTH_PREREGISTRATION.json"), j("SALTS.revealed.json"), j("SYNTH_PUBLIC_KEY.json")
    freeze = j("SYNTH_ENGINE_FREEZE.json")
    man = j("MANIFEST.json")

    check("preregistration_sha256", sha((bundle / "SYNTH_PREREGISTRATION.json").read_bytes()) == freeze["preregistration_sha256"])
    check("salt_commitment", sha(canon({"sealed": sal["sealed"], "meta": sal["meta"]})) == sal["commitment"])
    check("status_line", rep["status_line"] == "AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL")

    # ---- every row re-derived
    by = {}
    bad = 0
    for r in rows:
        w = world(sal["sealed"][r["salt_index"]], r["family"], r["index"])
        if not check(f"data_sha:{r['family']}:{r['index']}", w["data_sha"] == r["data_sha"]):
            bad += 1
        dv, vv, tt = evaluate(r["program"], w)
        ok = abs(dv - r["dev"]) < 1e-9 and abs(vv - r["verify"]) < 1e-9 and abs(tt - r["sealed"]) < 1e-9
        if not check(f"row:{r['salt_index']}:{r['family']}:{r['index']}:{r['arm']}", ok,
                     {"recomputed": [dv, vv, tt], "reported": [r["dev"], r["verify"], r["sealed"]]}):
            bad += 1
        by.setdefault((r["family"], r["arm"]), []).append(tt)

    # ---- family means
    for fam, arms in rep["families"].items():
        for arm, obj in arms.items():
            mine = float(np.mean(by[(fam, arm)]))
            check(f"mean:{fam}:{arm}", abs(mine - obj["mean"]) < 1e-9, {"mine": mine, "reported": obj["mean"]})
            check(f"n:{fam}:{arm}", obj["n"] == len(by[(fam, arm)]))

    # ---- hypotheses recomputed with the frozen rules
    def per_salt(fam, arm, si):
        return float(np.mean([r["sealed"] for r in rows
                              if r["family"] == fam and r["arm"] == arm and r["salt_index"] == si]))

    def both(fam, a, b, margin):
        return all(per_salt(fam, a, si) - per_salt(fam, b, si) >= margin for si in (0, 1))

    h = {
        "H1_synth_beats_scan2_D3": both("D3", "SYNTH", "SCAN2", 0.08),
        "H2_synth_beats_equal_D3": both("D3", "SYNTH", "EQUAL", 0.05),
        "H3_synth_beats_random_D3": both("D3", "SYNTH", "RANDOM_T", 0.08),
        "H4_primitive_load_bearing": both("D3", "SYNTH", "PEEL", 0.04),
        "H4b_synth_beats_scan2_D4": both("D4", "SYNTH", "SCAN2", 0.08),
        "H7_no_regression_core": all(both(f, "SYNTH", "SCAN2", -0.02) for f in ("PARITY3", "P5")),
        "H8_transfer": both("XFER", "SYNTH", "SCAN2", 0.08),
        "H12_no_regression_dnf2": both("DNF2", "SYNTH", "SCAN2", -0.05),
    }
    for k, v in h.items():
        check(f"hyp:{k}", bool(rep["hypotheses"][k]) == bool(v), {"recomputed": v, "reported": rep["hypotheses"][k]})

    # ---- meta and compounding sealed numbers from the reported genomes
    def genome_sealed(g, fam):
        out = []
        for salt in sal["sealed"]:
            for i in range(rep["worlds_per_family"]):
                w = world(salt, fam, i)
                out.append(evaluate(g["program"] if "program" in g else g, w)[2] if "program" in g else None)
        return out

    sel = j("SYNTH_SELECTED.json")
    def recheck(block):
        vals = []
        for r in sel[block]:
            w = world(sal["sealed"][r["salt_index"]], r["family"], r["index"])
            dv, vv, tt = evaluate(r["program"], w)
            check(f"selected:{block}:{r['salt_index']}:{r['index']}",
                  abs(dv - r["dev"]) < 1e-9 and abs(vv - r["verify"]) < 1e-9 and abs(tt - r["sealed"]) < 1e-9)
            vals.append(tt)
        return float(np.mean(vals))

    p2 = rep["phase2_meta"]
    p3 = rep["phase3_compounding"]
    check("meta_select_sealed", abs(recheck("meta_declared") - p2["sealed_meta_test"]["declared"]) < 1e-9)
    check("meta_synth_sealed", abs(recheck("meta_synth") - p2["sealed_meta_test"]["synth"]) < 1e-9)
    check("inherit_sealed", abs(recheck("inherit") - p3["sealed"]["inherited"]) < 1e-9)
    check("fresh_sealed", abs(recheck("fresh") - p3["sealed"]["fresh"]) < 1e-9)
    check("H6_inheritance", bool(p3["sealed"]["inherited"] >= p3["sealed"]["fresh"] + 0.05)
          == bool(rep["hypotheses"]["H6_inheritance_compounds"]))
    check("H5_meta", bool(p2["sealed_meta_test"]["synth"] >= p2["sealed_meta_test"]["declared"] + 0.05)
          == bool(rep["hypotheses"]["H5_meta_synth_beats_select"]))

    # ---- verdict rule
    gates = pre["gates"]
    hv = lambda k: rep["hypotheses"][k]
    passed = sum(1 for g in gates if hv(g))
    verdict = ("SYNTHESIZED_OPERATOR_AND_INHERITANCE_SUPPORTED" if passed == len(gates)
               else "PARTIAL" if passed >= 5 else "NOT_SUPPORTED")
    check("verdict", rep["verdict"] == verdict, {"recomputed": verdict, "reported": rep["verdict"]})

    # ---- manifest + merkle
    root = sha(canon({k: v for k, v in man["files"].items()}))
    check("merkle_root", root == (bundle / "MERKLE_ROOT.txt").read_text().strip(), {"mine": root})
    for name, digest in man["files"].items():
        if name in ("MANIFEST.json", "MERKLE_ROOT.txt", "VERIFICATION_RESULTS.json"):
            continue
        check(f"file:{name}", sha((bundle / name).read_bytes()) == digest)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        k = Ed25519PublicKey.from_public_bytes(bytes.fromhex(man["public_key"]))
        k.verify(bytes.fromhex(man["signature"]), canon({k2: v for k2, v in man["files"].items()}))
        check("manifest_signature", True)
    except Exception as exc:
        check("manifest_signature", False, str(exc))

    out = {"ok": not FAIL, "checks": len(FAIL) == 0, "failures": FAIL[:20],
           "n_failures": len(FAIL), "rows_rechecked": len(rows), "verdict": rep["verdict"],
           "gates_passed": f"{passed}/{len(gates)}"}
    print(json.dumps(out, indent=1))
    (bundle / "VERIFICATION_RESULTS.json").write_text(json.dumps(out, indent=1))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
