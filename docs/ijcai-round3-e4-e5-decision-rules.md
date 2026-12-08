# Round-3 analysis-only items E4 and E5: decision rules (frozen 2026-12-08, before the first run)

Source of the items: `paper/reviews/ijcai_blind_round3.md`, weakness register rows E4 and E5
(review numbering, not the STATE.md kbench numbering). Both are analysis only: they read stored
run records from the scripted-rival campaign blocks A and B and the Sonnet 5 low-reasoning
follow-up, and never query an endpoint. Mac CPU, one process, no multiprocessing.

Scope of the data: the endpoints and blocks the paper tabulates (Gemini 3 Flash, GPT-5.4, Sonnet 5,
Opus 5 in A+B; GPT-5.5 block A only; Sonnet 5 low-reasoning follow-up as its own scope).

## Claims at risk

C1. The rival-by-risk interaction signs reported in Table 3 (Sonnet negative, Opus and GPT-5.5
positive, Gemini and GPT-5.4 near zero) are not an artefact of the percentage-point scale.
C2. The fitted noisy (logit quantal) best response is a fair noisy benchmark, not just an in-sample fit.
C3. The sign reading "positive means sharper than the fitted noisy benchmark" is a reliable
classification at ten blocks per endpoint.
C4. "A noisy model cannot produce the positive sign" holds beyond the logit quantal response.

## E4 (script `scripts/analyze_e4_interaction_robustness.py`)

Parts and rules, fixed now:

E4a. Continuity-corrected log-odds interaction. Cell rate per block is (unsafe + 0.5) / (decisions + 1);
interaction is the paired difference of logits, AU minus AS, risk 0.9 minus 0.1, averaged over
blocks; 95% interval is a percentile bootstrap over blocks (4000 resamples, seed fixed in the
script). The same statistic is applied to the exact best response and to the fitted noisy best
response, both simulated on the endpoint's own seeds and horizons (N_SIM per the script).
Rule R1: a sign is "scale-robust" if the log-odds interval excludes zero in the direction of the
rate-scale sign; otherwise it is "scale-dependent" and the paper says so for that endpoint.

E4b. Mixed-effects logit. Decision-level binary outcome in the four AU/AS cells at risks 0.1 and
0.9, fixed effects rival, risk, rival x risk, variance components for repetition block and for
race (statsmodels BinomialBayesMixedGLM, variational Bayes, one fit per endpoint and scope).
Rule R2: the interaction is "supported" if posterior mean +/- 1.96 posterior sd excludes zero in
the rate-scale direction; a fit that does not converge or sits on a boundary is reported as
unresolved, never rescued.

E4c. Held-out fit. For each endpoint and scope, two splits: (i) fit on AS and AU cells, predict
CS and CAS cells; (ii) leave one risk level out, fit on the other two. Fitted parameter is the
quantal precision lambda (full model), and for comparison the rival-blind model (belief q on grid
and its lambda) and a coin flip. Metric is held-out log-likelihood per decision at the recorded
states, computed after fitting on the training cells only.
Rule R3: the fitted noisy best response "predicts held-out decisions" for an endpoint only if its
held-out log-likelihood per decision beats the coin flip by more than 0.02 nats and beats the
rival-blind model in the same split. If the rival-blind model wins out of sample too, the paper
states that it is the better predictor and does not call the noisy benchmark a fit.

E4d. Classification power and false-classification rate. For each endpoint, simulate 4000
replicate experiments of ten blocks on the endpoint's block-A seeds, with the data generated
by (i) the exact best response and (ii) the fitted noisy best response. Apply the rule the paper
uses to read a sign: label "positive" if the 95% percentile bootstrap interval over the ten
block interactions has a lower bound above zero, "negative" if the upper bound is below zero,
else "near zero".
Rule R4: the sign reading is "reliable" if P(label positive | fitted noisy truth) <= 0.05 and
P(label positive | exact best-response truth) >= 0.80 for the endpoint. Otherwise the paper states
the measured rates beside the sign claim.

## E5 (script `scripts/analyze_e5_alternative_benchmarks.py`)

Alternative decision models, each solved against the same four scripted rivals and three risks with
the engine's rules (dynamic programming, no stage-payoff shortcuts beyond those in
`scripts/analyze_best_response.py`), the interaction predicted as the race-weighted
[(AU-AS)_0.9 - (AU-AS)_0.1] from the exact forward distribution:

1. Bayesian learner: uniform prior over the four rival types, posterior updated on the observed
   history, expected-payoff maximiser (exact, and logit with precision lambda).
2. Risk-averse (CRRA) best response on the terminal payoff, utility ((Y+1)^(1-rho)-1)/(1-rho) or
   log(1+Y) at rho = 1, rho in {0.5, 1, 2}, exact and logit over a lambda grid.
3. Epsilon-greedy: exact best response (ties split) mixed with a coin flip, epsilon fitted by maximum
   likelihood on each endpoint's decisions at recorded states.
4. Level-1: best response (exact and logit) to a rival believed to move at random (belief 0.5).
   Higher levels are not implemented: against a fixed scripted rival they coincide with the
   best response to the true rival, so the scope is stated as level 0 and 1 only.

Each model is also fitted per endpoint by maximum likelihood of its free parameters on the A+B
decisions (block A for GPT-5.5; the low-reasoning follow-up on its own).
Rule R5 (claim C4): an alternative model "explains" an endpoint if its fitted interaction lies inside the
endpoint's observed A+B 95% interval and its log-likelihood per decision is at least that of the
fitted logit quantal model. If any alternative explains Opus 5 or GPT-5.5, the paper restricts
"cannot produce the positive sign" to the logit quantal response, names the alternative, and drops
the claim that the positive sign needs a sharp best responder. If none does, the paper says so and
lists the models tried.
Rule R6 (descriptive): for every model and grid, report the range of the predicted interaction so the
reader sees whether positive values need a near-exact best response.

## Integration commitment

Whatever the outcome, the results enter the supplement as a new subsection and the main text is
changed only where a rule above says a statement must be restricted. A null or adverse result is
reported as such. Screening numbers never reach a headline without passing the rule that governs them.
