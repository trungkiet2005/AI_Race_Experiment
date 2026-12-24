# STATE

## Now
2026-12-24 23:46 VN (Claude): journal corrections applied after the user's go-ahead. (1) Risk crossings are now solved on the model instead of interpolated on the 0.05 grid (`crossing()` in `scripts/build_tis_numbers_and_figures.py`): beta = 2 reference 0.63 to 0.64, GPT-5.4 0.68 to 0.67, Gemini 0.92 to 0.93, Sonnet (beta 2) 0.65 to 0.64, Opus (beta 2) 0.53 to 0.52, fixed-behaviour range 0.72 to 0.93; confirmed by a second bisection. (2) "12 of 15 cells" STAYS: the earlier "7 of 15" was a bug in `formal/check_best_response.py` (tied actions were recorded as half Unsafe but moved the state as Safe). On the race lengths actually played it is again 12 (block A). The best-response interaction on those lengths is +26.8 (A) and +36.9 (B), now stated in the text beside +33.3.

- 2026-12-09 07:06 VN: TiS revision after simulated panel r1 done in `paper/journal_tis/` (30 pp, gate pass at HEAD, 0 errors, 0 undefined, numbers traced, anonymity clean). EGT rerun per Amendment 1 finished (`results/derived/egt_llm_population/`): effect holds at strong selection (four endpoints +31 to +59 points), weak at finite mutation (+2 to +8, below the +10 rule), loses the 95% criterion at doubled matrix noise; matched risk lever shifts the weak-selection crossing from 0.66 to 0.68 to 0.92. E5: GPT-5.5 16 of 16 (rendering-robust positive), Opus 5 1 of 16 (provider content filter, partial). Common contract: Gemini 3 Flash and GPT-5.4 untestable (decoder failure, token cap). Next: simulated panel round 2 on `paper/journal_tis/main.pdf`.
- 2026-12-09 06:40 VN LANE SPLIT (two Claude sessions found working in this repo at once): the session that wrote commit abfb86b owns `scripts/build_tis_numbers_and_figures.py`, `paper/journal_tis/generated/` and `figures/`, and the EGT rerun outputs. The session that wrote 3764b15 and eb3109c owns E5 and common-contract collection (`scripts/run_common_contract_resume.sh` pid 95880, Opus probe pid 92769), `references.bib`, `cover_letter.tex` and the prose edits of `main.tex` (Sections 1, 2, 4 and the Policy and Limitations sections). EGT sections 5.x of `main.tex` (5.1 to 5.6, abstract, conclusion, highlights) are written by whoever reaches them first: run `git pull`/`git status` and check `git log -3 -- paper/journal_tis/main.tex` before editing, commit immediately after editing.
- 2026-12-08 21:30 VN: VENUE SWITCH. Target is now the journal Technology in Society (Elsevier), advisor's first choice; IJCAI 2027 dropped. Venue facts read on the official pages: docs/VENUE_JOURNAL_20261208.md. Advisor asked for a theoretical (EGT) analysis like the AAMAS version. Journal port goes to paper/journal_tis/.
IJCAI 2027 port of the behaviour paper (`paper/ijcai/`), body 7 pages, refs p8-9.
Story (2026-11-23, after the quantal fit): title "Self-Play Rates Are Not Risk Profiles: Five LLM Endpoints Against Fixed Rivals in an AI Race". Two benchmarks bracket the rival x risk interaction sign: exact best response (+33.3) and a noisy (logit quantal) best response fitted per endpoint (negative for all). Sonnet 5 and Gemini 3 Flash match the noisy benchmark (Sonnet -25.9 vs predicted -24.1); Opus 5 and GPT-5.5 show the exact benchmark's sign, which noise cannot produce; Sonnet 5 with reasoning on departs from both (-35.2 vs +0.1). A rival-blind model (race position + fixed belief) fits 4/5 endpoints better than the noisy best response.
Reviews: round 1 (pre-reframe) 4.3/10 reject; round 2 6/5/4, AC borderline reject ~25% (`paper/reviews/ijcai_blind_round2.md`); round 3 running.

- 2026-12-08 22:00 VN: journal manuscript drafted in `paper/journal_tis/` (main.tex anonymised, title_page.tex, highlights.tex, references.bib, generated/ macros from artefacts). Gate `python3 scripts/gate_tis_manuscript.py` passes (git-archive build, 0 errors, 0 undefined, fonts embedded, anonymity clean, numbers regenerate; 25 pages). EGT with measured LLM strategies: `results/derived/egt_llm_population/` (rules `docs/egt-llm-population-rules-20261208.md`). E1: 15 of 16 cells in; verdict rendering-dependent for Sonnet 5 (interaction +44 to +54 in three renderings vs -18.9 campaign); 16th cell and E5 (Opus 5, GPT-5.5 x four renderings) running on Kaggle under the user's 2026-12-08 21:45 go-ahead.

## Lanes and owners
- Mac Claude: Kaggle Benchmarks campaign E2/E8, paper integration, review loop.
- Subagent: E5 code port (`kaggle/benchmarks/ai_race_scripted_context_mapping.py`), code only.

## Running jobs
- 2026-12-09 07:06 VN: none. All kbench runners finished (E5 collector tree stopped 05:00, pids in `results/_build/e5/killed_pids_20261209.txt`; common-contract runner pid 95880 exited). EGT rerun finished.

## Collected (2026-11-23)
- E2 block B: complete for Gemini 3 Flash, GPT-5.4, Sonnet 5, Opus 5; GPT-5.5 missing 2 cells (quota). Block C: AU@0.9 missing for all routes (quota), not tabulated.
- E8 refused routes: AS@0.1, AU@0.1, AU@0.6 only.
- Analysis `scripts/analyze_scripted_replication.py` -> `results/derived/scripted_replication/`. Pooled A+B rate interaction: Sonnet -25.9 [-30.9,-20.7], Opus +22.3, Gemini -4.7 (Holm .049), GPT-5.4 +1.1. Integrated into paper (Table 2, supplement S5.3).
- Kaggle quota: most accounts now exhausted; reconcile state with `scripts/reconcile_ijcai_revision.py --dry-run`.

## Next steps (journal)
1. Run simulated TiS panel round 2 on `paper/journal_tis/main.pdf`; fix, loop until accept.
2. Optional experiments if a reviewer asks: CS and CAS rival cells under other renderings (rebuild the matrix), Opus 5 renderings once the provider filter allows, Gemini 3 Flash and GPT-5.4 under a decoder that accepts a reasoning trace or a larger token cap (a different contract, declare first).
3. Manual: see Manual steps.

## Next steps (IJCAI, superseded by venue switch)
Review rounds 2 and 3 both scored 6/5/4 (AC borderline reject ~25%): text fixes have plateaued; remaining must-items are experiments that need Kaggle Model Proxy quota (exhausted on nearly all accounts 2026-11-23).
1. When quota returns: E5 = scripted AS/AU x risk 0.1/0.9 under the other three prompt renderings (task `kaggle/benchmarks/ai_race_scripted_context_mapping.py`, ready and verified), Sonnet 5 first, then Opus 5 and GPT-5.5. Declare a plan before the first request.
2. Common decoding contract for all five endpoints (reasoning low, 1024 tokens) on AS/AU x 0.1/0.9: Opus and GPT-5.5 already; Sonnet done (E4); add Gemini 3 Flash and GPT-5.4.
3. Complete GPT-5.5 block B (AS@0.6, AU@0.9) and a third block on new seeds for the interaction cells.
4. Remaining round-3 text items: T9/T10 compress Sec 4.3-4.4, T11 novelty vs Akata/Payne, T13 confirmatory definition, T14 figure footnote, T15 block-B column, T19 archive contents, T20 vocabulary; supplement Table 6 code strings; Fig 1c label overlap.
5. Rerun a blind panel after each experiment lands.
6. Submission: IJCAI abstract 2027-01-04 AoE, full paper 2027-01-11 AoE.

## Decisions ledger
- 2026-12-09: Opus 5 stays partial after one failed probe (plan Amendment 2); Gemini 3 Flash and GPT-5.4 common-contract cells recorded as contract failures, no larger cap requested (plan Amendments 2 and 3). EGT rules were written after the behavioural data were seen; the manuscript says so and does not call them preregistered.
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
- Journal cover letter `paper/journal_tis/cover_letter.tex`: fill the corresponding author block and confirm the sentence that the work is not under consideration elsewhere (the IJCAI 2027 version was not submitted).
- Journal: fill `paper/journal_tis/title_page.tex` TODO items (corresponding author, CRediT roles, funding wording, competing interests .docx), confirm the generative AI declaration text in `main.tex`, insert the public repository link, exclude `collection_receipt.json` files (they name Kaggle accounts) from any archive you submit, confirm the author list.
- Confirm the manuscript text was written by the authors, with AI tools used only for editing and code (IJCAI AI-use policy; statement is before the references in `paper/ijcai/main.tex`).
- Note: under the standing "method papers only" rule this is a findings paper; the user chose it for IJCAI.
