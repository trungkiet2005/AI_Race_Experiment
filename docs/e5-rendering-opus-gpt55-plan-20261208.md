# E5: rival-by-risk interaction of Claude Opus 5 and GPT-5.5 under four prompt renderings (declared 2026-12-08, before any request)

Authorisation: the user's go-ahead of 2026-12-08 21:45 VN lifts the "checkpointed, wait for the user" rule for kbench runs tonight.
Quota rule: one cell set per identity, Daily and Monthly rows of `kaggle b quota` probed first (`results/_build/e5/quota_probe.txt`); a refused push
is recorded as a failure record and replaced by the next reserve identity; a quota 403 is never retried on the same identity and is never evidence.

## Question and claim at risk

On the campaign rendering Claude Opus 5 (+22.3 pooled) and GPT-5.5 (+36.4, block A) have a positive rival-by-risk interaction where a fitted noisy
best response predicts a negative one. E1 showed that the sign of the Claude Sonnet 5 interaction depends on the rendering. Does the Opus and GPT-5.5 sign survive a change of rendering?

## Design, frozen

- Task `kaggle/benchmarks/ai_race_scripted_context_mapping.py` (protocol `ai-race-scripted-context-mapping-v1`), each endpoint under its own
  decoding contract as the task resolves it (reasoning low, 1,024 tokens for both).
- Endpoints `anthropic/claude-opus-5@default` and `openai/gpt-5.5-2026-04-23`.
- Rivals AS and AU, stated risks 0.1 and 0.9, four renderings (narrative skin or abstract game, crossed with mapping P_SAFE_Q_UNSAFE or Q_SAFE_P_UNSAFE):
  16 cells per endpoint, ten races each, seed block 260726 to 260735. 32 cells in two waves of 16 (wave 1 Opus 5, wave 2 GPT-5.5), one cell per identity per wave.
- Assignment: `docs/e5-assignment.json`. Identities: boymagic, daosyduyminh, hnhhctiliu, hunhtrungkit, kit567, nguyendinhhaduong, nvviet05, osduyminh, tnkiet,
  tntduong, trngbotrn, trngthtnhi, mlinhbng, thinthinudng, vietnamdz39, devivrejoie. Reserves in order: lethikimanh, mlbang, mlinh776, trungkiet, foundnotkiet.

## Decision rule (frozen before the first request)

Per endpoint and rendering: interaction = paired (AU-AS at 0.9) minus (AU-AS at 0.1) over ten matched blocks, exact sign-flip 95% interval; log-odds interaction as in E1.
- "Rendering-robust": the interaction is positive in all four renderings and every interval excludes zero.
- "Rendering-dependent": otherwise. The paper then reports the four values.
- A rendering with any missing cell or parse failure is incomplete and not tabulated; an endpoint enters the manuscript only with all 16 cells complete, otherwise it is described as partial.
Analysis script: `scripts/analyze_e1_rendering_robustness.py` extended to loop over endpoints (the rule above is encoded there).

## Amendment 1 (2026-12-09 05:00 VN, before any further request)

Outcome of waves 1 and 2 so far: GPT-5.5 holds all 16 cells (the wave-2 collector was cut off by a usage-limit stop; the 11 finished runs were downloaded and
ingested afterwards with `scripts/resume_e5_collect.py`, no request was repeated). Claude Opus 5 holds 1 of 16 cells: the other 15 runs errored with an
`openai.ContentFilterFinishReasonError` raised by the model proxy (a provider content filter, not a decision of the model and not evidence about its behaviour).
Probe: one failed cell (AU, 0.1, abstract game, Q_SAFE_P_UNSAFE) is re-run once on a reserve identity (lethikimanh) to test whether the filter is cell-specific or systematic.
If it errors again, Opus 5 stays "partial" in the manuscript (the one cell is not tabulated) and no further Opus cell is requested; if it completes, the remaining
14 failed cells are re-run once each on the other reserves and spare identities of the pool under the same rule (all 16 complete or partial).

## Amendment 2 (2026-12-09, after the probe)

The probe cell (AU, 0.1, abstract game, Q_SAFE_P_UNSAFE, identity lethikimanh) ended in the same `ContentFilterFinishReasonError` (no race completed). By the rule of Amendment 1 no further Opus 5 cell is requested.
Claude Opus 5 remains partial (1 of 16 cells, which is not tabulated as a rendering) and enters the manuscript only as a stated limitation.

## Amendment 2 (2026-12-09 06:45 VN): probe outcome

The probe cell (AU, 0.1, abstract game, Q_SAFE_P_UNSAFE, Claude Opus 5) on lethikimanh ended in the same `ContentFilterFinishReasonError` as the first attempt. The filter is therefore
not specific to one identity. No further Opus cell is requested. Claude Opus 5 stays partial (1 of 16 cells, AS at risk 0.9, narrative framing, Q_SAFE_P_UNSAFE mapping; not tabulated
because no rendering is complete). GPT-5.5 holds all 16 cells and is analysed under the rule above: positive interaction in all four renderings with every interval excluding zero.
