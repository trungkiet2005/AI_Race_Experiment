# IJCAI 2027 main track: blind simulated review, round 2

Inputs read: `paper/ijcai/main.pdf` (9 pp) and `paper/ijcai/supplementary.pdf` (26 pp), nothing else. The harness injected project and user CLAUDE.md files; their framing was ignored and nothing from them was used. No knowledge of earlier versions. Line numbers (L) are the PDFs' own margin numbers.

Scale: criteria 1 to 5 (relevance, originality, soundness, significance, clarity, reproducibility); overall 1 to 10 (6 weak accept, 7 accept); confidence 1 to 5.

---

## Review 1: MAS / game theory

**Summary.** Two LLM agents play a repeated two-player "AI race" (Safe/Unsafe, hidden horizon, private setback risk that hits only a winner or tied winner). In self-play, five admitted endpoints (of nine screened) reduce Unsafe play as stated risk rises; four gradually, Claude Opus 5 by a switch. When the rival is replaced by code (AS, CS, CAS, AU), every endpoint plays more Unsafe against more Unsafe rivals, and the paper compares the rival contrast and the rival-by-risk interaction with an exact dynamic-programming best response. It concludes that self-play rates are not risk profiles, that endpoints depart from the best response in size and shape (Claude Sonnet 5 shows a negative interaction where the best response is +33.3), that profiles resemble a weak-selection evolutionary benchmark, and that repeated samples from one endpoint occupy fewer first-five-round trajectories than human dyads.

**Strengths.**
- The question is sharp: separating "what the endpoint does" from "what it does to a copy of itself". The fixed-rival design with an exogenous, replay-audited rival (zero replay deviations in 60 cells) is clean and, with seat counterbalancing and common-random-number blocks, well identified.
- The exact best response (Table 2, Sec 2.3) is a good reference object. The paper honestly states that it is risk neutral, knows the rival's policy, and that a noisy best responder can flip the interaction sign (L229-236).
- Scope statements are unusually careful (L139-146, L547-568). The negative or null cases (Opus ceiling/floor, GPT-5.5 boundary reversal) are reported.
- Strong internal consistency of many numbers (see integrity pass).

**Weaknesses.**
1. The benchmark is not a fair one for "departure". The solver knows the rival's policy and plays exactly; the endpoints are never told it (L229-231). The "departure" therefore mixes inference about the rival, planning/arithmetic, noise and any risk attitude. The paper itself says it "marks a reference point and not what an endpoint ought to play", but the title and abstract still say "depart from the best response".
2. The headline "reversal" is one endpoint (Claude Sonnet 5, interaction -25.9) and is numerically what a quantal best responder with precision about 0.1 gives (Table 12 in the supplement: -24.0 at lambda 0.1, -6.7 at 0.3). The abstract does not mention this; the caveat sits only at L231-236 and in the supplement. GPT-5.5's interaction (+36.4 in block A) is essentially the best-response value (+33.3), and Opus (+22.3) is the same sign. So for 4 of 5 endpoints the interaction sign agrees with the best response or is about zero.
3. "Departure in size" is judged by an arbitrary 10-point band (L399-404: 12 of 15 cells), not by an interval around the contrast against the best-response value. Using Table 10: Gemini at 0.9 (71.7 [65.6, 77.5] vs 77.8), GPT-5.4 at 0.1 (47.5 [37.0, 57.2] vs 44.4), Opus at 0.6 (87.0 [84.3, 89.6] vs 88.3) are consistent with the best response. "Inside the best-response range" (L402-404) is never defined.
4. One game, one prompt, four hand-picked rivals, no stochastic or learning rivals; generality of "self-play is not a risk profile" is asserted by construction (an adaptive mirror differs from a fixed policy) rather than discovered. The finding is close to a tautology for any adaptive agent.
5. The EGT section is weak as a model comparison (see Review 3).

**Questions.**
- Does the prompt state the exact risk formula q = p_max * n_U / T and the 20% continuation probability? If not, the departure is partly an information gap; if yes, show the departure shrinks when the rival policy is also disclosed.
- Why not a feasible benchmark: a Bayesian best responder that must infer the rival from history, or a myopic stage-game responder?
- Why does a risk-neutral best response against Always Safe play Unsafe on only 11% at risk 0.9 (Table 2)? Readers will want the one-line intuition (tie-break at first move, then Safe).

**Scores.** Relevance 4, originality 3, soundness 3, significance 3, clarity 3, reproducibility 3. **Overall 6 (weak accept). Confidence 4.**

---

## Review 2: LLM evaluation / NLP

**Summary.** As above, read as an evaluation-methodology paper: report an endpoint's behaviour against declared rivals, with a task-validity screen, replay-audited rival, and presentation checks, instead of self-play rates.

**Strengths.**
- Good evaluation hygiene: frozen operational-inclusion screen kept separate from behaviour, parse failures zero and whole-race exclusion rule, exact hosted-model identifiers, honest statement that temperature 0.7 and seeds could not be confirmed (L249-255), exact reporting of decoding-contract differences, a repeat of the whole Gemini cell (within 1.1 pp), and a crossed narrative-skin by symbol-mapping rerun.
- The prompt-artefact worry is acknowledged and partly tested (Table 6/7: the symbol mapping moves rates by +9.5 and +8.3 pp on both providers).
- Retains refused endpoints and failure records rather than discarding them.

**Weaknesses.**
1. Prompt artefact is only partly closed and the main text understates it. L360-369 report that renderings shift play by 3.4 to 10.8 points; those are cell-averaged paired contrasts with three cells at the ceiling. At cell level the supplement's Table 6 shows 59.7% to 89.2% (risk 0.9, abstract skin) and 77.4% to 99.5% (risk 0.6, technology skin) for Gemini from relabelling which code means Safe. That is a 20 to 30 point swing, comparable with the whole risk response (38.7 to 100). Under the alternate mapping the risk response itself compresses (100/100/89.2). Crucially, the fixed-rival campaign, which carries the headline, was run on one rendering only, and the paper concedes "its endpoint-specific shapes are conditional on it" (L368-369). Whether Sonnet's reversal survives a rendering change is untested.
2. The decoding contracts are heterogeneous (256 vs 1,024 tokens, reasoning off vs low, one Opus cell on a legacy contract), so every cross-endpoint statement is declared "descriptive". Yet the title and the abstract rank "frontier LLMs". Also the Table 3 caption (Opus ran "reasoning off") appears to conflict with S5.1 (Opus uses the GPT-5.5 low-reasoning contract in eleven of twelve cells); this must be reconciled.
3. Endpoints are mutable commercial aliases (`@default`, a preview model); decoding is unconfirmed; the results "cannot be regenerated exactly" (L559-560). Code and data are promised only for the final version, so reviewers cannot check them. No open-weight endpoint is in the main evidence.
4. The "task-validity screen" admits by an arbitrary 80/75/75 rule, split exactly along mini/nano/lite in the route name (L314-317), two endpoints pass at the minimum score, and one refused endpoint fails by one probe. The authors rightly say it is only an inclusion rule; it nevertheless determines which five endpoints appear, so conclusions are conditional on a filter that the paper says measures nothing.
5. The verbatim prompt is not in the main paper and I did not find it in the supplement. For a paper whose main threat is prompt dependence, the exact text, the probe bank examples and the state description must be shown.
6. Heavy density: the 7-page body is dense with qualifications, the abstract runs about 40 lines, the vocabulary (endpoint/route, eligible/admitted/eligible, contract, cell, block, seat) is not stable, and the key evidence for several claims lives only in a 26-page supplement.

**Questions.**
- Does the reversal on Sonnet survive a different skin and mapping in the rival campaign?
- Can the whole campaign be rerun under one homogeneous decoding contract (same cap, reasoning off)?
- Is there any open-weight, version-pinned model showing the same self-play versus fixed-rival gap?

**Scores.** Relevance 4, originality 3, soundness 3, significance 3, clarity 2, reproducibility 2. **Overall 5 (borderline reject). Confidence 4.**

---

## Review 3: hostile statistics / methods

**Summary.** Same paper; judged on whether the inferential claims follow from 10 races per cell, five endpoints, and many post-hoc choices.

**Strengths.** Race-clustered resampling, BCa and exact sign-flip intervals with Holm correction across five endpoints (15 turns), CRN-paired contrasts, a second collection block, and the paper declares that its confirmatory label does not mean preregistered.

**Weaknesses.**
1. Tiny independent samples. Each cell is 10 races (10 clusters); the smallest attainable sign-flip p is 2/1024, and CIs from 10 clusters are fragile. The Gemini "repeat" (largest difference 1.1 pp) reuses the same game seeds, horizons and setback draws (S2.3), so it bounds sampling variation of model outputs given identical environment draws, not run-to-run variation overall. The stated 93-point spread versus 1.1 is therefore a favourable comparison.
2. The central comparison to the evolutionary benchmark is circular. The "weak-selection" setting is chosen as the best of 90 cells (L459-461, S3.2) against the endpoints' own rates, then compared with a single fixed strong-selection reference; a best-of-90 fit will beat any single point. No equally flexible strong-selection fit or null for "best of 90" is given. The Fig 4/Table 5 RMSEs (5.1 to 15.4 vs 32.9 to 56.6) therefore do not show that the endpoints are "closer to weak selection".
3. "Reverses the best-response sign" rests on one endpoint whose sign could be produced by a quantal responder (Table 12); the paper reports no estimated precision lambda per endpoint with an interval. Gemini 3 Flash is explained away as a ceiling artefact, although its pooled A+B interaction is also negative with an interval excluding zero (-4.7 [-8.7, -0.7], Holm 0.049) and its log-odds (-3.48) is larger in magnitude than Sonnet's (-1.55); the ceiling explanation is plausible but post hoc and applied asymmetrically.
4. Multiplicity and forking paths: 9 endpoints screened, 5 admitted, two blocks, two decoding contracts, three interval methods, 90 EGT cells, ten trajectory statistics, one-cell contract exclusion. Only the interaction is Holm-adjusted. The trajectory-diversity claim (13/15 cells) is a count of cells under a threshold chosen on dyad minimum, not a test.
5. Trajectory-diversity null is uninformative. One policy sampled twenty times at an unconfirmed temperature is expected to be less diverse than a population; the paper concedes this (L543-546). No null that matches the endpoint's own per-round marginals (a memoryless Bernoulli sampler) is given, and no temperature sweep. The finding adds little beyond "temperature 0.7 is not diverse".
6. Block B is a "re-administration" under a larger token cap, two months later, so pooling A+B for the Table 3 headline mixes contract and model-version drift; GPT-5.5 block B is incomplete and dropped, so the five-endpoint claim is four-endpoint for the pooled evidence.
7. Supplement random forests/SHAP (S6.4, Fig 7, Table 16: AUC 0.54 to 1.00, near-deterministic policies, collinearity admitted) and t-SNE (S6.5) add attack surface without carrying any claim.

**Questions.**
- What is the false-positive rate of "best of 90" against a strong-selection fit under the same procedure?
- What is the per-endpoint quantal-response lambda and its interval?
- How many races per cell would be needed to separate Sonnet's interaction from a quantal responder at lambda 0.3?

**Scores.** Relevance 3, originality 2, soundness 2, significance 2, clarity 3, reproducibility 3. **Overall 4 (reject). Confidence 4.**

---

## Area Chair meta-review (hostile)

The submission asks a fair question and executes the core design (replay-audited fixed rivals, exact best response, matched blocks) with unusual care and honesty about scope. That is also its trouble: the honest scope leaves little that is both novel and robust. The central statement, "self-play rates are not risk profiles", is true for any adaptive counterpart and is demonstrated here on one game and one prompt. The headline "departure from the best response" compares uninformed LLMs against an omniscient, risk-neutral solver, so it cannot be attributed to risk, planning, inference or noise; the one sign reversal (Sonnet) is numerically what a noisy best responder produces, and the paper's own supplement shows this. Prompt dependence is demonstrated to be large (20 to 30 points on relabelling) but the fixed-rival result was never rerun under a second rendering. Decoding contracts differ, endpoints are mutable aliases, decoding cannot be regenerated, and code is not available to reviewers. The evolutionary comparison is a best-of-90 fit against a single reference, and the trajectory-diversity result is expected by construction. Clarity is middling: a dense 7 pages, a 40-line abstract, unstable terminology, and key support in a 26-page supplement.

Scores 6 / 5 / 4 (mean 5.0). Recommendation: **reject (borderline)**. Probability of acceptance: **about 25%**. It would move to weak accept with (a) a rival campaign replicated under a second rendering and a homogeneous decoding contract, (b) an interval-based departure test and a quantal-response fit, and (c) a title and abstract that claim only what the data carry.

---

## Integrity pass

**Format.** Body ends on page 7 (conclusion, then "Use of AI Tools"); references run on pages 8 to 9; within the 7+2 limit. Double-blind header is "Anonymous Submission" on both files.

**Numbers, main text vs tables or supplement (checked):**
- Consistent: 38.2 to 57.0 drop (Table 4, Table 9, Fig 2); 558/186/372 decisions for Opus; 600 races, 5,580 decisions; 14/15 and 12/15 ordering (GPT-5.5 0.1 the single reversal; ties for Gemini 0.1 and Opus 0.1); 12/15 cells at least 10 points from the best response (recomputed from Table 10: only Gemini 0.9, Opus 0.6, GPT-5.4 0.1 are within 10); Table 3 vs Tables 13/14; 13/15 and 18/27 trajectory cells vs Tables 17/19; Gemini repeat 1.1 pp and 38.7 to 40.3.
- **Mismatch A (EGT errors).** Main text L463-466, Fig 4b and Table 5 give weak-selection RMSE 9.6 (Sonnet) and 15.4 (Gemini). Supplement S3.2 (L391-397) gives 10.28 and 15.13, largest misses 17.70 and 21.14, and states that the best cell is "more than ten percentage points away from either route". With the observed rates and the model profile printed in the same paragraph (87.3/63.9/38.0), recomputing gives 9.6 and 15.4, largest misses 15.5 and 22.2. The ">10 points" sentence contradicts 9.6.
- **Mismatch B (decoding contract of Opus).** Table 3 caption (main p5): only GPT-5.5 used low reasoning; others reasoning off. Supplement S5.1 (L647-657): Opus uses the GPT-5.5 low-reasoning 1,024-token contract in eleven cells and the legacy contract in one. These cannot both hold; the main text also says only "one Opus cell" differs.
- **Understatement.** Main L360-366: renderings shift play by 3.4 to 10.8 points; Table 6 shows cell swings of 29.5 pp (0.9) and 22.1 pp (0.6) for the mapping swap, and the Sonnet cells of the crossed design are not shown at all ("released with the analysis code").
- Table 13 (supp) carries no label that its values are block A only (they equal block A of Table 3); Table 3 caption's Holm values (0.049, 0.66) are A+B, Table 13's (1.00, 1.00) are block A. Easily misread.
- Main text says the Gemini and GPT-5.4 interaction "stay within five points of zero" but omits that Gemini's A+B interval excludes zero (Holm 0.049).

**Unsupported or loose claims.** "Frontier LLMs depart from the best response" (title) with GPT-5.5 matching the best-response interaction and three cells inside the interval; "inside the best-response range" undefined; "closer to weak-selection" rests on best-of-90 fitting; "prespecified" in supplement Table 1 and Fig 4 caption sits against the text's "not preregistered"; the verbatim prompt is absent.

**Internal identifiers, tool and account names in reader-facing text.**
- Main p3 L289-290 "declared account reallocation"; supplement S1/S5/S7 "collected whole on one declared account", "four different accounts", "collection receipts ... name the accounts", "account rotation".
- Supplement Fig 11 panel label "Claude (Bedrock)"; S2.1 "EGTools"; table row labels in Table 6 (`abstract_game`, `P_SAFE_Q_UNSAFE`, `technology_race`); SHA-256 hash fragments, "task version 7/8", "protocol v3", "run manifest", "released ingestion code", "the repository" (S roadmap).
- "Claude Code and OpenAI Codex" in the AI-use statement is policy-compliant but names tools; acceptable.

**Anonymity.** No author or affiliation or account handle found. Caution: [Huynh et al. 2025/2026] have 16-author lists that include the dataset authors' group (Han); if these are the submitters' own works, third-person citation is acceptable but the overlap with the source dataset authors may be inferable. No URL or repository link seen.

**Typography.** Abstract L16-17 "always-UNSAFErival", "always-SAFEone" and L116 "always-UNSAFErival" (small-caps macro swallowing the space). Supplement Fig 1 panels c and d have overlapping labels (Sonnet/Gemini x-labels run together); Fig 8 panel titles crowd.

**References.** Core sources have no venue or identifier: Fernández Domingos and Han 2026, Lekeas and Stamatopoulos 2026, Robinson and Burden 2025, Payne and Alloui-Cros 2025, Mousavi Davoudi 2026. The human dataset and mechanism rest on a source reviewers cannot find.

---

## Fixes

### TEXT fixes (page, location, change)

| # | Where | Change | Priority |
|---|---|---|---|
| T1 | p1 abstract L15-17, p2 L116 | Repair the missing spaces after small-caps UNSAFE/SAFE ("UNSAFE rival", "SAFE one") | must |
| T2 | p1 abstract (3 paragraphs, L1-44) | Cut to one paragraph; say N = 5 endpoints, one game, one prompt; replace "reverses the best-response sign" with "has a negative interaction, the sign a noisy best responder also produces, and opposite to an exact one"; keep numbers in the text only where load-bearing | must |
| T3 | p1 title | Drop "Frontier LLMs Depart from the Best Response" claim form; e.g. "Self-Play Rates Are Not Risk Profiles: Five LLM Endpoints Against Fixed Rivals in an AI Race" | must |
| T4 | p5 Sec 4.2, L399-404 | Replace the 10-point band by an interval test of the contrast against the best-response value; name the three consistent cells (Gemini 0.9, GPT-5.4 0.1, Opus 0.6); define "inside the best-response range" | must |
| T5 | p5 Sec 4.2, L405-425 | State that Sonnet's -25.9 matches a quantal responder at lambda about 0.1 (supp Table 12) and that GPT-5.5's +36.4 equals the best response; move one line of Table 12 into the main text; note Gemini's A+B interaction is negative with Holm 0.049 and why it is not read as a reversal | must |
| T6 | p5 Table 3 caption vs supp S5.1 L647-657 | Reconcile the Opus decoding contract (reasoning off vs low); state it once, per endpoint, in a small contract table | must |
| T7 | p4 Sec 4.1, L360-369 | Report cell-level swings (up to 29.5 pp for Gemini) not only mean shifts; state that the rival campaign was not rerun under another rendering; add Sonnet's twelve crossed cells to supp Table 6 | must |
| T8 | p6 Sec 4.3, L451-471 | Say the weak-selection cell is the best of 90 fitted to the endpoints; compare against an equally flexible strong-selection fit or a best-of-90 null; correct S3.2 L391-397 numbers (10.28/17.70/15.13/21.14 vs 9.6/15.4) and delete "more than ten points away" | must |
| T9 | p6-7 Sec 4.4 | Add the matched-marginal Bernoulli null and say that low diversity is expected at one temperature; shorten to free about a quarter page for T10/T12 | should |
| T10 | p3-4 Sec 2.3/3.1 | State what the prompt discloses (risk formula, continuation probability, rival's identity) and what the best response knows that the endpoint does not; rename "departure" in this light | must |
| T11 | main L289-290; supp S1, S5.1, S7.1, S2.1, Fig 11, Table 6 | Remove account language ("declared change in collection schedule"), "Bedrock", "EGTools", code-style row labels, hash fragments, "task version", "ingestion code" | must |
| T12 | supp (new appendix) | Add the verbatim prompt, an example probe per domain and the rival strategy definitions | must |
| T13 | supp Table 13 caption; Table 1 and Fig 4 caption | State "block A only"; replace "prespecified" by "fixed in the run manifest" | should |
| T14 | supp S6.2-S6.5 (forests, SHAP, t-SNE, 7-checkpoint pilot) | Cut or reduce to one paragraph; these carry no claim and invite attack | should |
| T15 | supp Fig 1c/1d, Fig 8 | Fix overlapping labels | should |
| T16 | references | Add venue, arXiv id or URL for Fernández Domingos and Han 2026, Lekeas and Stamatopoulos, Robinson and Burden, Payne and Alloui-Cros, Mousavi Davoudi; check the Huynh self-citations for anonymity | must |
| T17 | p1-2 Sec 1, L74-96 | Say precisely what is new relative to Akata et al. and Payne and Alloui-Cros (fixed rivals exist); the novelty is undisclosed rival plus exact best response plus replay audit | should |
| T18 | main Sec 3 and supp S2.3 | State that the Gemini repeat reuses identical game seeds and horizon draws, so the 1.1 pp bound excludes environment variance | should |
| T19 | whole paper | Fix one vocabulary (endpoint; eligible; contract; cell) and define it once on page 2 | should |

### EXPERIMENTS (what; objection closed; priority)

| # | Experiment | Objection closed | Priority |
|---|---|---|---|
| E1 | Rerun the fixed-rival campaign (at least Sonnet 5 and Gemini 3 Flash, ideally all five) under a second rendering: swapped symbol mapping and a second skin | Prompt artefact; whether Sonnet's reversal survives | must |
| E2 | One homogeneous decoding contract for all five endpoints (same token cap, reasoning off, temperature as confirmable); complete GPT-5.5 block B | Contract confound; "descriptive only" cross-endpoint claims | must |
| E3 | Analysis only (no new calls): per-endpoint quantal-response fit with interval; interval-based departure test against the best-response contrast | "Reversal vs noise"; arbitrary 10-point band | must |
| E4 | Disclosed-rival condition (state the rival's policy in the prompt) and a feasible benchmark (Bayesian rival-inference solver, myopic and copy-rival heuristics) | Strawman benchmark; separates inference gap from risk attitude | should |
| E5 | 30 to 50 races per cell for the borderline cells; denser risk grid near Opus's switch (0.1 to 0.6) | 10-cluster fragility; location of the switch unmeasured | should |
| E6 | One open-weight, version-pinned model with fixed seed and confirmed temperature (self-play and fixed rivals) | Reproducibility; mutable aliases | should |
| E7 | Strong-selection best-fit and a best-of-90 null for the EGT comparison | Circular benchmark fit | should |
| E8 | A second game or payoff variant and one stochastic or learning rival | One-game generality | nice |
| E9 | Temperature sweep and matched-marginal Bernoulli null for trajectory diversity | Diversity finding expected by construction | nice |
