# Literature Consistency Audit

- **Verdict**: **PASS**
- **Scope**: Full-model (in-sample) consistency check
- **Total Violations**: `0`

## 1. Blair Quarter-Wave & Helmholtz Peak Tracking
- Max peak RPM delta vs analytical Blair curve: `370.3` rpm (limit `<= 400.0` rpm)
- Peak shift monotonic (`peak_rpm(215) > peak_rpm(295)`): `True` (10500 vs 9000 rpm)

## 2. Cd = 0.92 Sonic Choke Ceiling
- Choke ceiling (`Cd=0.92`, `d=19 mm`): `216.9115` kg/h
- Sobol samples checked: `16384`
- Curve rows checked: `231`
- Choke violations: `0` (max ratio `0.7879`)

## 3. Bellmouth Entry-Loss Diminishing Returns Above 52 mm
- 2nd difference across `D_RUN` (52, 54, 56 mm) < 0: `True` (`d2 = -0.010475` kW)
