# Round-3 E1: rival-by-risk interaction under four prompt renderings (declared 2026-12-08, before any request)

## Question and claim at risk

Round-3 reviewer objection R2-1: the interaction of the Always-Unsafe minus Always-Safe
contrast with stated risk, reported on one prompt rendering, may be an artefact of that
rendering. The paper currently says only that the interaction was not re-measured under other
renderings (main text, section 4.2).

## Design, frozen

- Task `kaggle/benchmarks/ai_race_scripted_context_mapping.py` (protocol
  `ai-race-scripted-context-mapping-v1`), verified offline by
  `scripts/verify_scripted_context_design.py` (all checks pass on 2026-12-08).
- Endpoint: `anthropic/claude-sonnet-5@default` only, its own decoding contract as resolved by the task
  (the contract of the scripted campaign: structured output, 1,024-token cap).
- Rivals AS and AU, stated risks 0.1 and 0.9, all four renderings (narrative skin
  `technology_race` or `abstract_game`, crossed with mapping `P_SAFE_Q_UNSAFE` or
  `Q_SAFE_P_UNSAFE`): 16 cells, ten races each, 160 races, seed block 260726 to 260735 (the canonical block).
- No rendering in this task is byte-identical to the prompt of the scripted campaign (design check),
  so all four renderings are collected here and compared with each other; the campaign's block-A
  interaction of -18.9 points is not compared with them.
- One slice per cell on one identity; a slice refused by a quota 403 at push validation is
  recorded as a failure record and replaced by the next unused identity of the reserve list,
  never retried on the same identity and never filled by another cell's data.

## Assignment (identities probed with `kaggle b quota` on 2026-12-08, daily 10 and monthly 100 dollars remaining)

Primary: boymagic, chiboiz, daosyduyminh, hnhhctiliu, hunhtrungkit, kit567, nguyendinhhaduong,
nvviet05, osduyminh, tnkiet, tntduong, trngbotrn, trngthtnhi (13 identities). Cells 14 to 16 run
sequentially after the first three finish on the same identities (a push on one identity replaces its previous task).
The cell-to-identity table is `docs/ijcai-round3-e1-assignment.json`. Reserve order: foundnotkiet,
vkhoinguyen, trungkiet.

## Decision rule (frozen before the first request)

For each rendering, interaction = paired (AU-AS at 0.9) minus (AU-AS at 0.1) over the ten matched
blocks, exact sign-flip 95% interval; also the continuity-corrected log-odds interaction.
- "Rendering-robust": the interaction is negative in all four renderings and every interval excludes zero.
- "Rendering-dependent": otherwise. The paper then states that the sign or size of the Sonnet
  interaction depends on the rendering and gives the four values.
- A rendering with any parse failure or incomplete cell is reported as incomplete, never tabulated.
Nothing from this run enters the headline claim of the paper unless all 16 cells complete; partial
results are described as partial.

## Amendment 1 (2026-12-08 21:46 VN by the clock, before any request for the missing cell)

Cell 15 (AU, risk 0.1, abstract_game, Q_SAFE_P_UNSAFE) was assigned to chiboiz, whose push was refused at validation
("Phone and identity verification required"; record `results/failed_runs/e1_chiboiz_push_refused_20261208.json`, 0 requests, not evidence).
It is moved to the next reserve identity, vkhoinguyen (probed with `kaggle b quota` at 21:46: daily 10.00 remaining, monthly 79.47 remaining).
Same task, same rule, same seed block; the cell is collected once and a quota or transport refusal is not retried on the same identity.
The decision rule above is unchanged; with the cell present the verdict is issued over all 16 cells (four renderings).
