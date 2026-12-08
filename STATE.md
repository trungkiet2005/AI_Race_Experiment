# STATE

## Now
- 2026-12-08 21:30 VN: VENUE SWITCH. Target is now the journal Technology in Society (Elsevier), advisor's first choice; IJCAI 2027 dropped. Venue facts read on the official pages: docs/VENUE_JOURNAL_20261208.md. Advisor asked for a theoretical (EGT) analysis like the AAMAS version. Journal port goes to paper/journal_tis/.
IJCAI 2027 port of the behaviour paper (`paper/ijcai/`), body 7 pages, refs p8-9.
Story (2026-11-23, after the quantal fit): title "Self-Play Rates Are Not Risk Profiles: Five LLM Endpoints Against Fixed Rivals in an AI Race". Two benchmarks bracket the rival x risk interaction sign: exact best response (+33.3) and a noisy (logit quantal) best response fitted per endpoint (negative for all). Sonnet 5 and Gemini 3 Flash match the noisy benchmark (Sonnet -25.9 vs predicted -24.1); Opus 5 and GPT-5.5 show the exact benchmark's sign, which noise cannot produce; Sonnet 5 with reasoning on departs from both (-35.2 vs +0.1). A rival-blind model (race position + fixed belief) fits 4/5 endpoints better than the noisy best response.
Reviews: round 1 (pre-reframe) 4.3/10 reject; round 2 6/5/4, AC borderline reject ~25% (`paper/reviews/ijcai_blind_round2.md`); round 3 running.

- 2026-12-08 22:00 VN: journal manuscript drafted in `paper/journal_tis/` (main.tex anonymised, title_page.tex, highlights.tex, references.bib, generated/ macros from artefacts). Gate `python3 scripts/gate_tis_manuscript.py` passes (git-archive build, 0 errors, 0 undefined, fonts embedded, anonymity clean, numbers regenerate; 25 pages). EGT with measured LLM strategies: `results/derived/egt_llm_population/` (rules `docs/egt-llm-population-rules-20261208.md`). E1: 15 of 16 cells in; verdict rendering-dependent for Sonnet 5 (interaction +44 to +54 in three renderings vs -18.9 campaign); 16th cell and E5 (Opus 5, GPT-5.5 x four renderings) running on Kaggle under the user's 2026-12-08 21:45 go-ahead.

## Lanes and owners
- Mac Claude: Kaggle Benchmarks campaign E2/E8, paper integration, review loop.
- Subagent: E5 code port (`kaggle/benchmarks/ai_race_scripted_context_mapping.py`), code only.

## Running jobs
- 2026-12-08 22:00 VN: (a) E1 cell AU 0.1 abstract Q_SAFE_P_UNSAFE on vkhoinguyen, driver `scripts/run_ijcai_e1_slice.sh`, log in `results/_build/ijcai_revision/E1_AU_0.1_abstract_game_Q_SAFE_P_UNSAFE_vkhoinguyen_*/log.txt`. (b) E5 campaign `python3 scripts/run_e5_campaign.py` (32 cells, wave 1 Opus 5, wave 2 GPT-5.5, plan `docs/e5-rendering-opus-gpt55-plan-20261208.md`, ledger `results/_build/ijcai_revision/e5_ledger.jsonl`). If the runner died, rerun only the cells whose ledger row is missing or failed with a driver call `scripts/run_e5_slice.sh IDENT STRAT RISK CTX MAP MODEL ROUTE`; a push refusal goes to the next reserve in the plan, never retried on the same identity. After cells land: `python3 scripts/analyze_e1_rendering_robustness.py`, `python3 scripts/build_tis_numbers_and_figures.py`, update main.tex Section 4.3 and the limitations, rerun the gate, commit, push.
- 2026-12-08 19:50 VN: pid 27068 no longer exists (`kill -0` fails); E4 contract-swap log ends 2026-11-23 06:44 UTC. Session 2026-12-08: text round T1-T20 + analysis-only E4/E5 (review numbering) on Mac CPU; no kbench job launched yet.
- E4 contract-swap cells (amendment 5, `docs/ijcai-revision-e4-assignment.json`), Mac pid 27068, log `results/_build/ijcai_revision/e4_stdout.log`. Outputs `results/frontier/scripted_opponent_contract_swap/{sonnet_low,opus_active}/`. Do NOT edit `scripts/run_ijcai_revision_slice.sh` while it runs (bash reads scripts incrementally; an edit broke slices on 2026-11-23).

## Collected (2026-11-23)
- E2 block B: complete for Gemini 3 Flash, GPT-5.4, Sonnet 5, Opus 5; GPT-5.5 missing 2 cells (quota). Block C: AU@0.9 missing for all routes (quota), not tabulated.
- E8 refused routes: AS@0.1, AU@0.1, AU@0.6 only.
- Analysis `scripts/analyze_scripted_replication.py` -> `results/derived/scripted_replication/`. Pooled A+B rate interaction: Sonnet -25.9 [-30.9,-20.7], Opus +22.3, Gemini -4.7 (Holm .049), GPT-5.4 +1.1. Integrated into paper (Table 2, supplement S5.3).
- Kaggle quota: most accounts now exhausted; reconcile state with `scripts/reconcile_ijcai_revision.py --dry-run`.

## Next steps (journal)
1. Integrate E1 (16th cell) and E5 results per the declared rules; add Opus 5 and GPT-5.5 rendering rows to the interaction section if all 16 cells of an endpoint are complete.
2. Common decoding contract cells (Gemini 3 Flash, GPT-5.4 on AS/AU x 0.1/0.9, reasoning low 1,024 tokens) not started; needs a plan in docs first.
3. To rebuild the evolutionary payoff matrix under other renderings, collect CS and CAS rival cells for each endpoint (not planned yet).
4. Manual: see Manual steps.

## Next steps (IJCAI, superseded by venue switch)
Review rounds 2 and 3 both scored 6/5/4 (AC borderline reject ~25%): text fixes have plateaued; remaining must-items are experiments that need Kaggle Model Proxy quota (exhausted on nearly all accounts 2026-11-23).
1. When quota returns: E5 = scripted AS/AU x risk 0.1/0.9 under the other three prompt renderings (task `kaggle/benchmarks/ai_race_scripted_context_mapping.py`, ready and verified), Sonnet 5 first, then Opus 5 and GPT-5.5. Declare a plan before the first request.
2. Common decoding contract for all five endpoints (reasoning low, 1024 tokens) on AS/AU x 0.1/0.9: Opus and GPT-5.5 already; Sonnet done (E4); add Gemini 3 Flash and GPT-5.4.
3. Complete GPT-5.5 block B (AS@0.6, AU@0.9) and a third block on new seeds for the interaction cells.
4. Remaining round-3 text items: T9/T10 compress Sec 4.3-4.4, T11 novelty vs Akata/Payne, T13 confirmatory definition, T14 figure footnote, T15 block-B column, T19 archive contents, T20 vocabulary; supplement Table 6 code strings; Fig 1c label overlap.
5. Rerun a blind panel after each experiment lands.
6. Submission: IJCAI abstract 2027-01-04 AoE, full paper 2027-01-11 AoE.

## Decisions ledger
- 2026-12-08: user go-ahead lifted the kbench checkpoint rule for tonight (use the Kaggle pool, declare plans first, one cell set per identity, no retry of quota 403 as evidence). Claude amended the E1 plan (cell moved from chiboiz to vkhoinguyen) and declared the E5 plan before any request.
- 2026-12-08: EGT result scope (Claude, forced by the data): LLM endpoints tip the population toward unsafe only at stated risk 0.9 (four of five; Opus 5 is the exception); no tip at 0.1 and 0.6; counterfactual risk lever descriptive only.
- 2026-12-08: target venue switched from IJCAI 2027 to Technology in Society (user, following advisor The Anh Han); fallbacks Advances in Complex Systems special issue (due 2027-06-30), then Chaos, Solitons & Fractals. Add an EGT theory section (advisor).
- 2026-11-23: claim that Sonnet 'reverses the best response' withdrawn; its interaction matches a fitted noisy best response (Claude, forced by quantal-fit result). Paper reports both benchmarks.
- 2026-11-22: target venue for the behaviour paper is IJCAI 2027 (user).
- 2026-11-22: project lives in `~/PhD_Farming/active/AI_Race_Experiment` on the Mac.
- 2026-11-22: paper was never submitted to AAMAS (user), so no dual-submission issue.
- 2026-11-22: user: "do anything for ijcai submission" (full autonomy on port, review loop, experiments, Kaggle quota).
- 2026-11-23: reframe around departure from exact best response (Claude, forced by E1 result).

## Manual steps for the user
- Journal: fill `paper/journal_tis/title_page.tex` TODO items (corresponding author, CRediT roles, funding wording, competing interests .docx), confirm the generative AI declaration text in `main.tex`, insert the public repository link, exclude `collection_receipt.json` files (they name Kaggle accounts) from any archive you submit, confirm the author list.
- Confirm the manuscript text was written by the authors, with AI tools used only for editing and code (IJCAI AI-use policy; statement is before the references in `paper/ijcai/main.tex`).
- Note: under the standing "method papers only" rule this is a findings paper; the user chose it for IJCAI.
