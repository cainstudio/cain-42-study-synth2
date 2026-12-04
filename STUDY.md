# synth2-inheritance-budget-2026-11-29

**AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL**

**Why this repository exists.** The inheritance advantage is a window, not a curve; parity from a small budget upward.

| | |
|---|---|
| OMEGA seal | OMEGA-000000968 |
| Seal verdict | ALLOWED |
| Sealed at | 2026-11-29T19:37:16Z |
| Merkle root | `1ae7844c47bdccfd360493800659f7477f7f0796a5e6f03f432c7239caf17f33` |
| Root matches seal | yes |
| Study verdict (from the bundle) | **PARTIAL** |
| Files | 15 |

## What this does not prove

A seal certifies that CAIN-42 re-ran this bundle's own verifier and the IP guard at sealing time. It does **not** prove the study's claim is true, it is **not** a third-party audit, and external reviewer attestations remain **0**. Read the bundle's own `*LIMITATIONS*` / `LIMIT*` document before citing a number. The study is a constructed microcosm unless its report says otherwise.

## Verify it

```bash
pip install cryptography
python3 verify_all.py --full        # runs this bundle's own verifier in a temporary copy
```

`verify_all.py` imports no CAIN code. The bundle's report and preregistration are inside `bundle/synth2-inheritance-budget-2026-11-29/`.

## Contents

- `LIMITATIONS.md`
- `MANIFEST.json`
- `MERKLE_ROOT.txt`
- `REPORT.md`
- `SALTS2.revealed.json`
- `SYNTH2_ENGINE_FREEZE.json`
- `SYNTH2_PREREGISTRATION.json`
- `SYNTH2_ROWS.json`
- `SYNTH2_RUN_REPORT.json`
- `SYNTH2_SELECTED.json`
- `SYNTH_PUBLIC_KEY.json`
- `VERIFICATION_RESULTS.json`
- `__pycache__/verify_synth_core.cpython-314.pyc`
- `verify_synth2_offline.py`
- `verify_synth_core.py`
