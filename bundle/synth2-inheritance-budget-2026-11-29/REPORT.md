# SYNTH-2 — the inheritance budget curve, and a guarded operator

**Verdict: PARTIAL** · gates 4/5 · AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL

| B | INHERIT | FRESH | diff |
|---|---|---|---|
| 2 | 0.9045 | 0.8016 | +0.1029 |
| 4 | 0.9045 | 0.9319 | -0.0273 |
| 8 | 0.9045 | 0.9319 | -0.0273 |
| 16 | 0.9045 | 0.9045 | +0.0000 |
| 32 | 0.9045 | 0.9045 | +0.0000 |

## Guarded operator (sealed)

| family | synthesised | declared | guarded |
|---|---|---|---|
| D3 | 0.9661 | 0.7405 | 0.9666 |
| D5 | 0.8967 | 0.7179 | 0.9084 |
| DNF2 | 0.9032 | 0.9983 | 0.9983 |
| XFER | 0.8898 | 0.7014 | 0.8950 |

## Hypotheses

- **H1_warm_start_pays_at_B2**: PASS
- **H2_advantage_shrinks_with_budget**: FAIL
- **H3_parity_at_B16**: PASS
- **H4_guard_removes_dnf2_regression**: PASS
- **H4b_guard_keeps_d3_gain**: PASS
- **H5_budget_monotone_for_both**: PASS
- **H6_governance**: PASS
