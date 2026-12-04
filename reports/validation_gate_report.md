# Validation Gate Report

- **Overall Active Gates Verdict**: **FAIL** (`all_active_gates_passed=False`)

## Gate 1 — Held-Out 5 mm Power Accuracy
- Status: **FAIL**
- E85 Mid-band (7,000–10,500 rpm) RMSE: `0.6139` kW (limit `<= 0.15` kW)
- E85 High-band (10,750–12,500 rpm) RMSE: `0.5800` kW
- E10 Status: `not_validated` (RC6 LOCO RMSE: `{'torque_nm': 0.509189468003466, 'pcp_bar': 0.05858215537385987}`)

## Gate 2 — Pairwise Method B & Spearman Rank
- Status: **FAIL**
- `1J_upper`: pairwise RMSE `0.0710` kW (<= 0.10), Spearman `0.9955` (>= 0.95), n=20
- `1J_lower`: pairwise RMSE `0.1117` kW (<= 0.10), Spearman `0.9895` (>= 0.95), n=20
- `5J_upper`: pairwise RMSE `0.2130` kW (<= 0.10), Spearman `0.9609` (>= 0.95), n=20
- `5J_lower`: pairwise RMSE `0.1001` kW (<= 0.10), Spearman `0.9805` (>= 0.95), n=20

## Gate 3 — Runner-Length Ordering (215 > 235 > 255 > 275 > 295)
- Status: **PASS**
- Evaluation: `leave_runner_out`
- `1J_upper` (PASS): 215:39.722 > 235:39.662 > 255:39.139 > 275:38.809 > 295:38.042
- `1J_lower` (PASS): 215:39.289 > 235:39.269 > 255:38.691 > 275:38.352 > 295:37.532
- `5J_upper` (PASS): 215:38.258 > 235:38.077 > 255:37.716 > 275:37.396 > 295:36.864
- `5J_lower` (PASS): 215:37.854 > 235:37.582 > 255:37.210 > 275:36.961 > 295:36.424

## Gate 4 — Bidirectional Bore Extrapolation & Support
- Status: **PASS**
- `50_54_to_56`: RMSE `0.3172` kW, bias `0.1829` kW (n=20)
- `52_56_to_50`: RMSE `0.9837` kW, bias `-0.2567` kW (n=182)
- Mahalanobis `d_99`: `6.4633`

## Gate 5 — Conformal 95% Coverage & 75 bar PCP Rule
- Status: **FAIL**
- Empirical 95% PI coverage (E85): `0.9938` (target `[0.92, 0.98]`)
- 75 bar PCP flag threshold: `0.05` (flagged curves: 145)

## Literature Audit
- Status: **PASS** (total violations: 0, scope: `full_model_in_sample`)
