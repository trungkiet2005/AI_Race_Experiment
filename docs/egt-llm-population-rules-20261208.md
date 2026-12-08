# EGT analysis with measured LLM strategies in the population (rules declared 2026-12-08, before the first run)

Purpose: the journal manuscript (Technology in Society) needs a finite-population evolutionary game analysis in which
each endpoint's measured behaviour is a fifth strategy next to AS, AU, CS and CAS. Mac CPU, one process, no model request.
Script: `scripts/analyze_egt_llm_population.py`. Output: `results/derived/egt_llm_population/`.

## Questions

Q1 Invasion. At each stated risk, can one copy of endpoint L take over a resident population of each scripted strategy,
and can one scripted mutant take over a resident population of L?
Q2 Stationary distribution. When L is added to the four reduced strategies, what is the long-run share of L, and does the
population Unsafe rate move compared with the four-strategy model?
Q3 Regulation lever. The stated risk is the lever a regulator can move. Where does the dominant strategy change, with and
without L? (Counterfactual described below.)

## Model (fixed)

Well-mixed population, Z = 100, pairwise-comparison (Fermi) imitation with selection strength beta, small-mutation limit,
as `ai_race/theory/evolution.py` (fixation probability reused unchanged). Because AU and CAS have identical payoffs
against AU, the embedded chain can have a non-simple eigenvalue; the stationary vector is therefore computed with
`mpmath` at 80 digits by solving the embedded chain with log-space fixation probabilities, not with `numpy.linalg.eig`.
beta in {2, 0.01}: 2 is the reference of the source study, 0.01 its human-fitted value. A descriptive sweep over
beta in {0.001, 0.01, 0.1, 0.5, 1, 2, 5} is reported but nothing is claimed from it.

## Payoff matrix for each endpoint L (5x5, per stated risk r in {0.1, 0.6, 0.9})

- scripted vs scripted: the exact enumerated matrix `results/frontier/egt_frontier_comparison_v2/egt_expected_payoff_matrices.csv`.
- L vs scripted X, X vs L: from block A of the scripted-rival campaign, `results/frontier/scripted_opponent_campaign/`
  (ten races per cell, seats counterbalanced). Per race and seat, expected payoff
  `(1 - r * unsafe_fraction * [seat won or tied]) * (stage payoff + prize)`, the setback lottery taken in expectation as in
  `ai_race/theory/payoffs.py`. Mean over the ten races. Block B, the context-mapping campaign and the contract-swap cells are not used.
- L vs L: mean of both seats over the ten mirror races at risk r in `results/frontier/baseline_campaign_v6/`.
- Unsafe rate of a monomorphic population of L: decision-weighted Unsafe frequency of those mirror races; of a scripted strategy:
  the diagonal of `egt_pair_unsafe_fractions.csv`.
- Uncertainty: percentile bootstrap over the ten races of every LLM-involving cell, 2,000 draws, fixed seed 20261208. Ten races per
  cell make these intervals approximate and probably too narrow.
- Pipeline check (reported, not a gate): the mean of recorded realised payoffs must agree with the mean expected payoff within
  three standard errors for each endpoint-by-risk block; the race-based Pi(AS, L) for an endpoint that plays Unsafe in every
  decision against AS is compared with the exact Pi(AS, AU).

## Decision rules

R1 L invades X if rho(L -> X) > 1/Z in at least 95% of draws; X invades L likewise. "Neutral" otherwise.
R2 L is "favoured" if its stationary share exceeds 1/5 in at least 95% of draws, "disfavoured" if below 1/5 in at least 95%.
R3 Tip: delta = population Unsafe rate with L (five strategies) minus without L (four strategies, same r, same beta).
Unsafe rate of a population = stationary-weighted sum of monomorphic Unsafe rates. The statement "L tips the population toward
unsafe" holds only if the 95% interval of delta is above +10 points; "toward safe" only if below -10; otherwise "no tip". All three
outcomes are reported, for all five endpoints, at both beta.
R4 The headline sentence of the theory section is written from R1 to R3 only. If the result differs by endpoint, the text says so;
if it differs by beta, the text says so. A claim that holds at beta = 2 but not at beta = 0.01 (or the reverse) is stated with that condition.

## Counterfactual risk lever (Q3), declared as a counterfactual

The measured behaviour of L at stated risk r0 is held fixed (its recorded action sequences), and the realised race is re-scored under
a true risk p on a grid of 0.05 to 0.95 in steps of 0.05; expected payoff is linear in p given the actions, so no new race is needed. Scripted
strategies are re-scored the same way, and scripted-versus-scripted entries are recomputed exactly at each p with the repository
payoff code. This describes an agent whose behaviour was calibrated at stated risk r0 while the true risk differs. It is not a
measurement of how L would behave if told p, and the text says so. For the four-strategy model, the dominant strategy
(largest stationary share) is reported along p. For each L and r0 the interval of p where L has the largest share is reported.

## Not done, by design

No finite-mutation chain (the small-mutation limit is the declared regime; a finite-mutation check at reduced Z is a next step if a reviewer asks).
No claim that the endpoints evolve; the meta-game treats each endpoint's measured policy as a fixed type (empirical game analysis).
No interpolation of endpoint behaviour between measured risk levels.

## Amendment 1 (declared before the second run; prompted by simulated review round 1, `paper/reviews/tis_sim_r1_20261208.md`)

Status of the rules above: they were written before the first EGT run but after the behavioural data had been collected and analysed, so they are
not preregistered against the behavioural data; the thresholds (+/-10 points, 95% of draws) were chosen knowing the behavioural results.

Changes, all applied in one rerun of `scripts/analyze_egt_llm_population.py`; the first run's outputs stay in git history (commit before this amendment).

A1 Bug fix. The Unsafe rate of a monomorphic L population was taken at its point estimate in every bootstrap draw, which gave zero-width intervals when the
share of L was 1. It is now recomputed from the resampled self-play races of the same draw (same race indices as the L-versus-L payoff). Rules R1 to R3 unchanged.
A2 Matched risk lever (replaces the fixed-behaviour lever as the headline lever). At true risk p the delegate is told p. Its payoff matrix is the measured matrix at the
nearest measured stated risks r_lo <= p <= r_hi in {0.1, 0.6, 0.9}, each re-scored under true risk p, mixed with weight w = (p - r_lo)/(r_hi - r_lo)
(a mixture of the two measured behaviours, i.e. interpolation of behaviour only between measured points); below 0.1 the 0.1 behaviour, above 0.9 the 0.9 behaviour.
At p equal to a measured stated risk this is exactly the measured matrix. Point estimates, both beta. The fixed-behaviour lever of the first run is kept as a second
curve, described as a miscalibrated delegate.
A3 Matrix-noise sensitivity. For risk 0.9, both beta, every endpoint: the bootstrap deviations of every L-involving payoff entry from its point estimate are multiplied by k in {2, 3}
(same draws, no new resampling); report the fraction of draws with a change in long-run Unsafe rate above +10 points and below -10 points.
A4 Finite mutation. Z = 20, uniform mutation probability 0.05 to one of the other strategies, pairwise-comparison update, exact stationary distribution of the full Markov chain
over compositions (sparse solve), beta in {2, 0.01}, point estimates, every endpoint and stated risk, plus the four-strategy reference. Compared with the small-mutation limit at the same Z = 20.
Population Unsafe rate = stationary expectation of the composition-weighted monomorphic Unsafe rates (an approximation that ignores interaction effects inside mixed populations).
A5 Full beta sweep over {0.001, 0.01, 0.1, 0.5, 1, 2, 5} at all three stated risks, point estimates, shown in an appendix figure.
