# Independent checks of the journal paper

| File | Checks |
|---|---|
| `RaceModel.lean` | Expected payoff is affine in the true risk (used by `scripts/build_tis_numbers_and_figures.py`); a crossing of one half exists inside the bracket and is unique for a decreasing curve; linear interpolation can miss it; the printed best-response rates give +33.3; ahead means more Unsafe choices |
| `check_best_response.py` | Exact best response against the four scripted rivals |
| `check_estimand.py` | Accounting of the 880 races; distance to the best response on expected and on realised race lengths |
| `check_egt.py`, `check_lever_beta2.py` | Stationary distributions and the crossing at beta = 2 |

Not covered by Lean: the fixation formula, the stationary chain, continuity and monotonicity of the simulated curves (these are assumptions of the crossing theorems), the statistics and the data.

`RaceModel.lean` compiles with Lean 4.35.0 and Mathlib v4.35.0, no `sorry`, axioms `propext`, `Classical.choice` and `Quot.sound` only. No Mathlib copy is shipped; run `lake env lean <path>/RaceModel.lean` from a Lake project that has it.
