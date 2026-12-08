# IJCAI 2027 blind simulated review, round 3

Scope. Read only `paper/ijcai/main.pdf` (pp. 1-9) and `paper/ijcai/supplementary.pdf` (pp. 1-27). After the PDFs were read, the harness injected a project CLAUDE.md (and user instructions). I ignored its framing and its numbers; every claim below comes from the two PDFs. Page numbers are PDF pages (main = M, supplement = S). Sub-criteria are scored 1-5, overall 1-10 (6 = weak accept, 7 = accept), confidence 1-5.

Paper in one line: "Self-Play Rates Are Not Risk Profiles". Five LLM endpoints that pass a task-validity screen play an idealised two-player AI race (SAFE/UNSAFE, stated maximum setback risk 0.1/0.6/0.9) against themselves and against four fixed rivals (AS, CS, CAS, AU). Behaviour is compared with an exact dynamic-programming best response and a fitted noisy (logit) best response. The headline is the sign of the rival-by-risk interaction, plus an evolutionary-benchmark shape comparison and a human-diversity comparison.

---

## Reviewer 1: multi-agent systems / game theory

**Summary.** The paper argues that a self-play rate couples the focal agent with an adapting copy of itself, so it cannot be read as the agent's response to risk. It holds the rival fixed in code (replay-audited), solves the single-agent DP exactly, and compares five endpoints with two benchmarks that predict opposite signs for the rival-by-risk interaction (exact BR +33.3 pp, fitted logit BR negative). Four endpoints split by sign, and one (Claude Sonnet 5 with reasoning) departs from both. Evolutionary-game and human-dyad comparisons are supporting analyses.

**Strengths.**
1. The identification argument is clean and genuinely useful. Self-play vs fixed rival is a different estimand, and the replay audit of the scripted rival (S10, "all 60 cells replayed clean") closes a real failure mode.
2. The exact DP best response (M3, Table 2, 6,000-race simulation check, |z| <= 1.5) is a proper game-theoretic reference. The interaction contrast is chosen because the two benchmarks disagree in sign, which is good design.
3. Honest scoping. Table 2 and the text do not present a positive AU-AS contrast as surprising (M3 l. 215-217). Opus's reversal in GPT-5.5 at risk 0.1 is reported as a ceiling artefact (S11).
4. Counterbalanced seats, common-random-number blocks, race-level clustering, sign-flip tests with Holm.

**Weaknesses.**
1. The exact best response is an oracle: it knows the rival's policy, the endpoints must infer it (M3 l. 218-220). "Departure from the best response" therefore conflates preferences (risk attitude), inference and noise. A Bayesian learner over the four rival types, or a risk-averse BR, is the natural third benchmark and is absent.
2. "Noise cannot produce the exact sign" (abstract l. 22-23) holds for one noise family (logit quantal response, single lambda). Table 12 (S12) shows the interaction is non-monotone in lambda: +2.4 at 0.01, +6.2 at 0.03, -24.0 at 0.1, +14.7 at 1, +29.4 at 3. A quantal response with larger lambda produces a positive sign. The negative prediction relies on the fitted lambda in 0.06-0.2.
3. One two-player game, one prompt rendering for the scripted campaign, five endpoints. The recommendation in M7 ("report endpoints against fixed rivals and both benchmarks") is admitted to be unvalidated beyond this game (l. 532-533).
4. No cross-play. The thesis is that self-play couples two copies; the obvious test of the proposed alternative (does a fixed-rival profile predict endpoint-vs-endpoint outcomes, which the paper says a "mixed pool" would estimate, M7 l. 529-532) is missing.
5. Section 4.3 (EGT shape): best of 90 settings fitted to three numbers per endpoint, and the paper itself says a drift-dominated regime is graded by construction (M6 l. 463-465). It shows little and occupies a third of a page.
6. Reasoning about "reacting to race state rather than to the rival" (M5 l. 419-424) is plausible but is shown only through in-sample likelihoods of a more flexible model.

**Questions.**
- What is the exact-BR interaction if the agent is risk averse (CRRA) or best-responds to a prior over rival types? Does the positive sign survive?
- Table 2, Always-Safe row: the first move is an exact tie and is "shown under one tie rule". Which rule, and what is the rate range across rules? The text says the contrast is identical, but the row rates are not.
- Why is CAS vs AU at GPT-5.5 risk 0.1 (100.0 vs 97.8) described as a ceiling when the CS rival also draws 98.9?
- Do CS/CAS cells (which are not used to fit lambda?) serve as held-out tests of either benchmark?

**Scores.** Relevance 4, Originality 3, Technical soundness 3, Significance 3, Clarity 3, Reproducibility 3. **Overall 6 (weak accept), confidence 4.** The design idea is sound and the exact BR is a real strength; I would accept if the benchmark family were widened and the claims narrowed.

---

## Reviewer 2: LLM evaluation / NLP

**Summary.** The paper is an evaluation-methodology paper for strategic LLM agents: do not read a self-play rate as a risk profile; report against fixed rivals. Evidence: five hosted endpoints, 20-probe task-validity screen, 10 races per cell, a crossed prompt-rendering check on two endpoints, and a human-trajectory comparison.

**Strengths.**
1. Unusually careful about prompt and parsing artefacts for this literature: strict one-line action parser, zero parse failures, whole-race exclusion rule, a crossed narrative-skin x symbol-mapping rerun (S10, Table 6, 7).
2. The task-validity screen (M4) is an honest attempt to avoid ranking models on a game they do not understand, and it is described with its own limits (not preregistered for three of nine routes; effectively a size proxy, S3).
3. Failure records and quota refusals are reported as failures, not data (S13, S10).
4. Hedged, scoped conclusions and a clear statement that endpoints are not a model population.

**Weaknesses.**
1. Prompt artefact, uncontrolled where it matters. The crossed rendering shows that the code mapping alone moves Gemini 3 Flash at risk 0.9 from 59.7% to 89.2% and the narrative skin moves rates by 3.4-10.8 pp (M5 l. 357-369; S10 Table 6). Yet the headline object, the rival-by-risk interaction, was collected under a single rendering only (M5 l. 367-369). A difference of differences on a [0,100] scale can change sign under a 30-point level shift. This is the main threat to the paper's central claim.
2. Decoding contract aliasing. The two endpoints that show the exact-BR sign (Claude Opus 5, GPT-5.5) are exactly the two run with reasoning "low" and a 1,024-token cap, while Gemini 3 Flash, GPT-5.4 and Claude Sonnet 5 ran with reasoning off and 256 tokens in block A (Table 3 caption, M5). The sign split is therefore perfectly confounded with the contract. The Sonnet-with-reasoning rerun partly argues against a reasoning explanation (it goes more negative), but it is four cells, one block, and also changes the token cap.
3. Effective temperature is not confirmed, seeds are stripped on Google routes and unconfirmed elsewhere (M3-4 l. 243-249). Closed endpoints cannot be regenerated, and block-to-block drift of up to 14 pp on the same endpoint (Sonnet -18.9 vs -32.9; Opus +29.2 vs +15.3, S14 Table 14) is larger than the headline "run-to-run <= 1.1 pp" (M4 l. 351-355), which is a repeat with identical game seeds.
4. Five endpoints, three providers, one game, one prompt version. Absolute and cross-endpoint comparisons are explicitly descriptive (S11), so the "split" into patterns is an observation about five particular API versions at one date, not a finding about LLMs.
5. Section 4.4 (trajectory diversity): a single decoded policy yields fewer distinct paths than a population of people; the paper concedes this (M7 l. 538-541). With the temperature unconfirmed, and Opus returning one trajectory, "13 of 15 cells below every dyad draw" is close to uninformative.
6. The human comparison uses a different game length (first five rounds only) and different decision interface, so "human range" is only a loose reference.
7. Clarity: the abstract is a very dense list of endpoint names and outcomes; "endpoint", "cell", "route", "block A/B", "interaction" are used before being defined; the main text needs S1-S5 to be understood (27-page supplement).

**Questions.**
- Does the interaction sign per endpoint survive the swapped P/Q code mapping and the abstract skin?
- If all five endpoints are run under one common decoding contract, do Opus/GPT-5.5 remain positive and Sonnet/Gemini remain negative?
- With temperature actually controlled (open-weight models), is the sign split a property of model families or of RLHF "SAFE/UNSAFE" word priors? The prompt (S27) uses the loaded words "SAFE"/"UNSAFE".

**Scores.** Relevance 4, Originality 3, Technical soundness 3, Significance 2, Clarity 2, Reproducibility 2. **Overall 5 (borderline reject), confidence 4.** Careful, but the key quantity is not shown to be robust to the very artefacts the paper itself documents.

---

## Reviewer 3: hostile statistics / methods

**Summary.** Ten matched blocks per endpoint-cell; interactions classified by whether intervals and Holm-adjusted sign-flip p values exclude zero or the benchmark predictions; benchmarks fitted in-sample to the same data.

**Strengths.**
1. Cluster-aware inference (race/block clustering), exact sign-flip tests whose minimum attainable p is stated (2/1024, Holm 0.029, M5 l. 390-395), and several honest sensitivity tables (S13-14).
2. Explicit disclosure of ceilings and floors; zero-width intervals are described as absence of variation (S26).
3. Checks that the human null is cluster-aware (S23-24).

**Weaknesses.**
1. Small n for the central claim. Interactions rest on ten blocks (block A) or twenty (A+B) per endpoint, with percentile/BCa bootstrap over ten clusters (M4 l. 265-267), which under-covers. Interval half-widths are 5-10 pp on interactions of -4.7 to +36.4.
2. Classification by absence of rejection. "Gemini 3 Flash and GPT-5.4 match the noisy benchmark" (abstract l. 20-22) means the observed interaction lies inside a wide predicted band (Gemini [-25.1, -3.5], GPT-5.4 [-17.0, +14.3], S15 Table 15). GPT-5.4: observed +1.1 [-3.9, 6.0], predicted -1.4, band includes zero; this is indistinguishable from "no interaction". Gemini: observed -4.7 [-8.7, -0.7] excludes the noisy point prediction -14.3 and, in block A, includes zero (-1.8 [-8.9, 2.9]; S11 text calls it "unresolved"). The abstract, S11, and Table 3 give three different statuses for Gemini.
3. Scale dependence. Opus's positive interaction is on the rate scale (+22.3 A+B); on the log-odds scale its pooled value is -1.13 [-2.29, 0.04] (S14, Table 14), the opposite sign and not resolved. GPT-5.4 is -0.38 [-0.69, -0.07] on log odds vs +1.1 on the rate scale; Gemini -3.48 [-4.04, -2.92] vs -4.7. The main text only says "log-odds interactions are unstable" (M6 l. 426-428). Three of four endpoints with a log-odds estimate are negative. The exact-BR sign claim is therefore scale-specific, and with 100%/0% cells the BR has no finite log-odds, so the scales cannot be compared.
4. In-sample "prediction". lambda is fit by maximum likelihood to the endpoint's own decisions against both rivals (blocks A and B), and its interaction is then simulated on the same seeds and compared to the same decisions (M3 l. 222-227; S13). Nothing is held out. The likelihood comparison in S15 Table 15 ranks a more flexible "rival-blind" model (an extra belief parameter) above the one-parameter noisy BR with no penalty (AIC/BIC/CV). The abstract's "fits four of five endpoints better than either benchmark" is unsupported for the exact BR, which has no likelihood in the table, and for Opus the noisy BR fits better (-0.621 vs -0.655).
5. Forking paths. Best-of-90 EGT cells fitted to three numbers (M6 l. 454-457); five-way classification based on the sign of intervals; 15 contrasts and five interactions Holm-corrected but dozens of other tests (S16 Table 16, S17) are not. Whether a pattern is "exact-like" or "noisy-like" is a post-hoc reading with no pre-declared decision rule.
6. Pooling across contracts. Table 3 A+B pools blocks with different token caps (and, for Opus, one cell on an older contract, S11), then reports Holm p < 0.001. Block B alone for Gemini is -7.6 [-12.2, -3.2]; block A alone is -1.8. The pooled number mixes a real contract change.
7. The "1.1-point run-to-run" figure comes from a repeat with identical game seeds (S5 S2.3 l. 292-299), so most of the variance is removed. The same endpoint's two-player arm in the group-size study (S26 Table 21, 10 races) differs from the 30-race baselines by 4.3 (68.8 vs 73.1) and 5.4 (vs 74.2) at risk 0.6.
8. Number-of-race issue: ten races per cell, and decision-level rates (186/93 decisions) are within-race dependent; the headline "rates" in Fig. 3a (decision-weighted) differ from the tiles in Fig. 3b (race-weighted block means) by up to 6.5 pp (Opus, risk 0.1: AU 100 minus AS 63.4 = 36.6 vs +30.1).
9. The diversity comparison compares 20 trajectories from 10 races (two correlated seats) with 20 trajectories from 10 human dyads; Hill q=0 counts of distinct sequences are driven by determinism, so near-deterministic policies score 1 mechanically.

**Questions.**
- What power does a ten-block design have to distinguish interaction +22 from -19? What is the false-classification rate of the decision rule under the null of no interaction?
- Report the A-only and B-only classification of every endpoint in the main text, and the classification under log-odds with a continuity correction.
- Why not fit lambda on AS/AU and predict the held-out CS/CAS cells?

**Scores.** Relevance 3, Originality 3, Technical soundness 2, Significance 2, Clarity 3, Reproducibility 3. **Overall 4 (reject), confidence 4.** The inferential claims on which the paper rests (signs of a difference of differences with ten clusters, scale-specific, in-sample benchmarks) are weaker than the abstract states.

---

## Area Chair meta-review (hostile)

**Decision prediction: reject (weak). Probability of acceptance about 0.25.** Scores 6 / 5 / 4 (mean 5.0, spread 2), below the IJCAI weak-accept line once discounted for the typical decision threshold.

**What is good.** A well-scoped methodological message (do not read self-play as a risk profile), an exact DP benchmark, a replay-audited fixed-rival design, scrupulous failure accounting and unusually honest limitations. Reviewers agree the paper does not fabricate and does not overclaim in the discussion.

**Why it likely fails.**
1. Significance and novelty are thin for a main-track paper: that a self-play rate is not an agent's response to a fixed rival is nearly definitional, the game and EGT benchmark come from prior work, and the contribution is an evaluation protocol demonstrated on one game with five closed endpoints. The recommendation is explicitly not validated beyond this game.
2. The technical core (the sign of the rival-by-risk interaction) is the least robust object in the paper: ten clusters per endpoint, scale-dependent sign for Opus and GPT-5.4 and Gemini, in-sample benchmark fits, one noise family, an oracle comparator, no rendering control for the scripted campaign, and a perfect alias between the sign split and the decoding contract.
3. Several statements in the abstract exceed the evidence: "noise cannot produce", "fits four of five endpoints better than either benchmark", the elevated Sonnet-with-reasoning pattern (40 races, one block), and the classification of Gemini/GPT-5.4 as "matching" noise by absence of rejection.
4. Reproducibility is bounded by closed endpoints with unconfirmed temperature/seed and 14-point block drift; code and records are promised, not visible in the review package.
5. Clarity: 27-page supplement needed to decode a 7-page body; the body spends about 2/3 page on two secondary analyses (EGT shape, trajectory diversity) instead of the interaction robustness.

**What would flip it.** Rendering-robust and contract-equalised interaction signs on more blocks, a Bayesian/risk-averse benchmark family, a held-out fit, and one cross-play or second-game validation of the recommendation. Without at least the first two the AC would not overrule the 4 and 5.

---

## Integrity pass

**Page budget.** Main body ends on p. 7 (Discussion, Limitations, "Use of AI Tools" in the right column); references on pp. 8-9. Compliant. Right column of p. 7 has about a third of a column free: room for a limitations paragraph without touching the limit.

**Numbers cross-checked and consistent.** 38.2-57.0 pp risk-response drop (M4) vs S3 Table 4 (38.7, 100.0, 40.3, 38.2, 57.0); 5,580 decisions = 60 cells x 93; 14/15 weak ordering, 12 strict; +16.5 smallest lower bound (Table 10); Holm 0.029 = 15 x 2/1024; 12 of 15 cells >= 10 points from BR (recomputed from Table 10); 18/27 and 13/15 below every dyad draw (S Table 18); 5.2-18.6 fewer trajectories, median 12.2 (recomputed from Table 20 and Table 18 means); P/Q rendering range 43.5-89.2 (Table 6); lambda 0.10 to 0.45 and -35.2 (Table 15, S13); Opus 186 UNSAFE at 0.1 and 372 SAFE above.

**Discrepancies and unsupported claims.**
- I1. Gemini 3 Flash's interaction has three statuses: "matches the noisy benchmark" (abstract, M1), "unresolved because both intervals contain zero" (S11, block A), and -4.7 [-8.7, -0.7] excluding zero (Table 3, A+B, Holm 0.049). Predicted point -14.3 lies outside its own A+B interval.
- I2. Abstract: "A model that reacts to the race position ... fits four of five endpoints better than either benchmark". S15 Table 15 has no likelihood for the exact BR; Opus fits the noisy BR better than rival-blind (-0.621 vs -0.655).
- I3. Abstract classifies four of five endpoints (and a sixth configuration); GPT-5.4 is not placed.
- I4. M4 l. 265-267 says intervals are percentile bootstrap; Table 3 says BCa (block A) and sign-flip (A+B).
- I5. Block A numbers dominate S11 (Opus +29.2, Sonnet -18.9) while the main text reports A+B (+22.3, -25.9) without saying so in S11; GPT-5.5 +36.4 (A only) appears beside A+B values in Table 3.
- I6. "Run-to-run <= 1.1 pp" (M4) vs N=2 arm of S26 Table 21 (68.8 vs 73.1/74.2 at risk 0.6) and 14-pp block drift (S14).
- I7. Table 10 / Fig. 3b effects vs Table 9 / Fig. 3a rates differ by up to 6.5 pp because of race-weighting; the Table 10 caption does not say so.
- I8. Title mismatch: S1 title and abstract say "Frontier LLMs Depart from the Best Response to Fixed Rivals in an AI Race"; main title is "Five LLM Endpoints Against Fixed Rivals in an AI Race".
- I9. M2 l. 75-79 ("none of them crosses a fixed, undisclosed rival ... none compares ... exact best response") is an absolute novelty claim on a fast-moving literature and the cited related work already uses fixed strategies (Akata, Payne and Alloui-Cros, Herr); needs hedge and a verified search statement.
- I10. "Claude patterns recur in a second collection block" (abstract): Sonnet yes (-18.9 / -32.9), Opus magnitude halves (+29.2 / +15.3), GPT-5.5 has no block B.
- I11. Supplement S2 calls the repeat "independent"; it shares all 30 game seeds.
- I12. "Confirmatory" is used for frozen-manifest, not preregistered, runs; three of nine screen verdicts and the last GPT-5.5 cells are explicitly not confirmatory but are used in the headline table.

**Internal identifiers, paths, tool names.**
- S22 Fig. 11 panel label "Claude (Bedrock)" (infrastructure name); also "Original baseline checkpoints", "Lite / newer-generation".
- S10 Table 6 shows code strings `abstract_game`, `technology_race`, `P_SAFE_Q_UNSAFE`, `Q_SAFE_P_UNSAFE`.
- S2 roadmap: "remain in the repository as extended artifacts"; S12 "the strategy its directory claims"; S9-12 "task file", "released analysis code", "collection receipts", "hash field", "run manifest".
- S26 l. 1262 "collected on different days and different identities" and S13 "usage quotas"/"provider usage limits" hint at account-level operations; S3 "protocol v3", S9 "version 3".
- Route strings with `@default` (S3 Table 2) are exact IDs (fine for reproducibility), but `@default` is an internal alias.
- M7 and S26 "Use of AI Tools": Claude Code and OpenAI Codex named (permitted disclosure; fine, but check venue wording).
- S4 Fig. 1 panel c: overlapping x-axis labels ("Claude Sonnet 5Gemini 3 Flash...").

**Anonymity.** Title page says "Anonymous Submission". No author names or affiliations found in either PDF. Reference list (M8) contains Huynh et al. 2025 and 2026 with 15+ authors and The Anh Han; cited in the third person, which IJCAI permits, but if these are the authors' own works they narrow the field. The harness context for this session names a project owner whose name matches one author in those entries; I did not use that in the scientific reviews, but it is a de-anonymisation risk to check. No account names, repo URLs, or Kaggle names seen. PDF metadata not inspected.

**Reproducibility statement.** M7 l. 564-568 says code, de-identified run records and checker "are provided with the supplementary material" while the supplementary PDF refers to a repository and "released analysis code"; the review package must contain the anonymised archive, otherwise reword.

---

## Weakness register

### TEXT fixes

| ID | Where | Change |
|---|---|---|
| T1 | M1 abstract | Cut ~30%. Lead with one finding sentence. State n (five endpoints, 10 blocks per cell). Place GPT-5.4. Replace "fits ... better than either benchmark" with "in-sample, better than the fitted noisy benchmark". Replace "noise cannot produce" with "a logit quantal response cannot produce". Mark the Sonnet-with-reasoning result as a 40-race follow-up. (I2, I3, I10) |
| T2 | M5 right column, paragraph after Table 3 | Reword Gemini/GPT-5.4 as "near-additive: inside the noisy band but also compatible with zero; the exact BR is excluded". State the matching rule. Move the log-odds column (S14 Table 14) into Table 3 and say Opus is -1.13 [-2.29, 0.04] on log odds. (I1) |
| T3 | M4 left, paragraph on intervals (l. 265-267) | Reconcile percentile vs BCa vs sign-flip; state ten-cluster under-coverage; mark A+B as pooling two decoding contracts. (I4) |
| T4 | M3 l. 222-227 and M5-6 l. 415-424 | State that lambda is fit on the same decisions it then "predicts"; say rival-blind has extra parameters and no penalty is applied; give the log-likelihood table or cut the claim. |
| T5 | M3 §2.3 (l. 200-220) | Name the benchmark "informed best response". Give the Always-Safe tie-rule rate range in the Table 2 caption. |
| T6 | M5 Table 3 caption and §4.2 | Say in the text (not only the caption) that Opus and GPT-5.5 are exactly the reasoning-low/1,024-token endpoints, and what the Sonnet reasoning rerun does and does not show. |
| T7 | M4 l. 351-355 | Say the repeat used the same 30 seeds; call 1.1 pp a floor; cite the 4-5 pp differences in S26 Table 21 and the 14-pp block drift. (I6, I11) |
| T8 | M5 l. 367-369 | State plainly that the interaction was not tested under crossed renderings and that the rendering effect is up to 30 pp. |
| T9 | M6 §4.3 | Compress to 3-4 sentences, drop RMSE ranking, say best-of-90 on three points per endpoint, push detail to S6-7. |
| T10 | M6-7 §4.4 | Compress; say effective temperature is unconfirmed and drives path diversity; reframe 13/15 and 18/27 as descriptive; drop the refused-route count. |
| T11 | M2 l. 75-79 | Soften "none of them"; add two sentences on what Akata, Payne and Alloui-Cros, Herr already do with fixed strategies and what is new here. (I9) |
| T12 | M7 §5 | Replace "we recommend" with "we propose"; add a limitations paragraph in the free third of the p. 7 right column (one game, oracle comparator, risk-neutral benchmark, closed endpoints). |
| T13 | M4 §3.2 and Table 3 caption | Define "confirmatory" as frozen-manifest and list which headline items are not. (I12) |
| T14 | M6 Fig. 3, M5 Table 10 caption (S11) | Footnote that Fig. 3a rates are decision-weighted and Fig. 3b effects are race-weighted block means (up to 6.5 pp apart). Check font sizes in Figs. 1-3. (I7) |
| T15 | M5 Table 3 | Add a block-B-only column and an explicit "n/a" reason for GPT-5.5. |
| T16 | M8 refs, S22 Fig. 11, S4 Fig. 1c | Check the Huynh entries for third-person framing; rename "Claude (Bedrock)"; fix overlapping labels. |
| T17 | S1, S2, S9-12, S26 | Align supplement title with main (I8); remove "repository", "directory", "task file", "identities", code strings in Table 6; replace with prose. |
| T18 | S14 Table 13 caption | Say which block each p refers to; S11 should report A+B beside block A. (I5) |
| T19 | M7 l. 564-568 | Say exactly what the anonymised archive contains; move the endpoint ID and decoding-contract table from S3 into the main text. |
| T20 | M1-3 | Define endpoint, cell, block, interaction before first use; use "endpoint" and "route" consistently; trim hedging. |

### EXPERIMENTS

| ID | What | Objection closed | Priority |
|---|---|---|---|
| E1 | Scripted AS/AU x 3 risks under the swapped P/Q mapping and the abstract skin (3 extra renderings x 6 cells x 10 races, about 180 races per endpoint) for Sonnet, Gemini, Opus, ideally all five. | Interaction is a prompt artefact (R2-1). | **Must** |
| E2 | Rerun AS/AU x 3 risks for all five endpoints under one common decoding contract (and Opus/GPT-5.5 under reasoning off, Gemini/GPT-5.4/Sonnet under reasoning low, 1,024 tokens). | Sign split is aliased with the decoding contract (R2-2, R3-6). | **Must** |
| E3 | Raise matched blocks from 10 to 30 per endpoint for the AS/AU cells, with a pre-declared classification rule written before the run. | Ten-cluster inference, forking paths (R3-1, R3-5). | **Must** |
| E4 | Analysis only: interaction on log-odds with continuity correction for data and both benchmarks; GLMM with block random effect; held-out fit (lambda from AS/AU, predict CS/CAS; leave-one-risk-out); power and false-classification rate of the decision rule. | Scale dependence, in-sample "prediction" (R3-3, R3-4). | **Must** |
| E5 | Analysis only: Bayesian learner over the four rival types, risk-averse (CRRA) BR, epsilon-greedy and level-k noise; interaction signs for each. | Oracle comparator; "noise cannot produce the sign" (R1-1, R1-2). | **Should** (cheap, near must) |
| E6 | Cross-play among the five endpoints (10 pairs x 3 risks x 10 races = 300 races); compare with fixed-rival profile and self-play. | Recommendation unvalidated (R1-4, AC-1). | **Should** |
| E7 | Second game or payoff variant with a known BR (e.g. different matrix/prize, or repeated PD with TFT). | One idealised game (R1-3). | **Should** |
| E8 | Open-weight replication on Kaggle with temperature 0/0.7/1.0 and confirmed seeds for 2-3 models. | Closed endpoints, unconfirmed temperature, diversity driven by decoding (R2-3, R3-9). | **Should** |
| E9 | Fresh-seed repeats of the AS/AU cells for Sonnet, Opus, Gemini (second independent administration). | Run-to-run bound is a same-seed floor (R3-7). | **Should** |
| E10 | Complete GPT-5.5 block B and the Sonnet-reasoning grid for all 12 cells (not 4). | Incomplete evidence behind the sixth pattern. | **Should** |
| E11 | Opus risk grid at 0.2-0.5 to locate the threshold. | Transition location not measured (M4 l. 345-347). | Nice |
| E12 | Participant-level and matched-length human comparison for the diversity result. | Different interface and length (R2-6). | Nice |
