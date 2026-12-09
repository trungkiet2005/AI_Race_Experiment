# Common decoding contract for Gemini 3 Flash and GPT-5.4 (declared 2026-12-09 04:53 VN, before any request)

Authorisation: user go-ahead of 2026-12-08 21:45 VN (kbench runs on the Kaggle pool). Quota rule: one cell set per identity, Daily and Monthly rows probed first;
a refused push is a failure record, never retried on the same identity, never evidence.

## Question and claim at risk

Claude Opus 5 and GPT-5.5 were collected with `reasoning=low` and a 1,024-token cap; Gemini 3 Flash and GPT-5.4 (and the campaign cells of Sonnet 5) under
`reasoning=none`. Does the reasoning-mode difference alone explain why only some endpoints show the rival-by-risk behaviour reported in the manuscript?
A prior swap on Claude Sonnet 5 (`results/frontier/scripted_opponent_contract_swap/sonnet_low`) did not turn its interaction positive (-35.2 under low reasoning).

## Design, frozen

- Task `ai_race_scripted_opponent` (protocol `ai-race-scripted-opponent-v1`), baked per cell by `scripts/bake_scripted_opponent_cell.py --add-reasoning-low <route prefix>`
  (the only change versus the campaign source: the route moves to the low-reasoning, 1,024-token contract), block A seeds (260726 to 260735), ten races per cell.
- Endpoints `google/gemini-3-flash-preview` (prefix `gemini-3-flash`) and `openai/gpt-5.4-2026-03-05` (prefix `gpt-5.4`).
- Rival AS and AU at stated risks 0.1 and 0.9: four cells per endpoint, one identity per cell.
- Assignment, Gemini 3 Flash: chinguyentran AS 0.1; huynhthitrang AS 0.9; loanothyphng AU 0.1; mlbang AU 0.9.
  GPT-5.4: mlinh776 AS 0.1; trungkiet AS 0.9; foundnotkiet AU 0.1; vkhoinguyen AU 0.9. Reserves in order: devivrejoie, mlinhbng, thinthinudng.
- Output: `results/frontier/scripted_opponent_contract_swap/gemini3flash_low` and `gpt54_low`.

## Decision rule (frozen)

Interaction = paired (AU - AS at 0.9) minus (AU - AS at 0.1), the same block-A estimator as the campaign, with the exact sign-flip 95% interval.
- "Contract explains the sign" for an endpoint: its interaction under the common contract moves to the opposite sign of its campaign value and the interval excludes zero.
- "Contract does not explain the sign": the sign is unchanged. Anything else: reported as inconclusive, with both values.
An endpoint enters the manuscript only with all four cells complete; a cell with parse failures, a provider filter error or a rejected request argument
(a route may refuse `reasoning`) is a failure record and the endpoint is reported as partial or refused, honestly.

## Amendment 1 (2026-12-09 04:54 VN, before any request was accepted)

The pushes on chinguyentran, huynhthitrang and loanothyphng were refused with "Phone and identity verification required for accounts created after 12/15/2025"
(failure records `results/_build/ijcai_revision/A_*_20261209045319`; no task was created, no request made). Their cells move to the declared reserves in order:
AS 0.1 Gemini 3 Flash to devivrejoie; AS 0.9 Gemini 3 Flash to mlinhbng; AU 0.1 Gemini 3 Flash to thinthinudng. The other five cells did not start
because of a shell syntax error in the driver while it was being read (no push happened); they are launched again on the same declared identities.

## Amendment 1 (2026-12-09 04:56 VN, before the next request)

Failure records: pushes by chinguyentran, huynhthitrang and loanothyphng were refused with "Phone and identity verification required for accounts created after 12/15/2025"
(no request reached the model; not evidence). Replacement from the declared reserve order: Gemini 3 Flash AS 0.1 on devivrejoie, AS 0.9 on mlinhbng, AU 0.1 on thinthinudng.
The runner of the other five cells (mlbang, mlinh776, trungkiet, foundnotkiet, vkhoinguyen) stopped after the push validated and before the run step, because the driver script was
rewritten while bash was executing it; those five are resumed with `SKIP_PUSH=1` (same baked source, no new push) and each runs once.

## Amendment 2 (2026-12-09 06:45 VN, outcome of the Gemini 3 Flash cells)

All four Gemini 3 Flash cells (identities mlbang, devivrejoie, mlinhbng, thinthinudng) ended in a run error within two minutes: under `reasoning=low` the route returned its reasoning trace
(`<think>...`) in the message content, which the task's structured action decoder rejects as invalid JSON, and the transport retries were exhausted. No race completed and no action was
substituted. By the plan's rule this is a refused contract, recorded as a failure, not as behaviour; Gemini 3 Flash is reported as untestable under the common contract and no further Gemini cell is requested.

## Amendment 3 (2026-12-09, outcome of the GPT-5.4 cells)

All four GPT-5.4 cells (mlinh776, trungkiet, foundnotkiet, vkhoinguyen) ended in `openai.LengthFinishReasonError`: under `reasoning=low` the route spent the whole 1,024-token cap (1,024 reasoning tokens)
before emitting an action, and the task's structured decoder had no action to read. No race completed and no action was substituted. This is a decoding-contract failure, not behaviour. No cell is requested at a larger
cap here, because a different cap would be a different contract from the one Claude Opus 5, GPT-5.5 and Sonnet 5 ran under. Neither endpoint enters the manuscript under the common contract; the question stays open for them.
