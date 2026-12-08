#!/bin/bash
# Runs the eight cells of docs/common-contract-gemini-gpt54-plan-20261209.md in parallel (they only wait on Kaggle).
cd "$(dirname "$0")/.." || exit 2
export PLAN="docs/common-contract-gemini-gpt54-plan-20261209.md"
S=scripts/run_ijcai_revision_slice.sh
$S chinguyentran AS 0.1 A swap_gemini &
$S huynhthitrang AS 0.9 A swap_gemini &
$S loanothyphng AU 0.1 A swap_gemini &
$S mlbang AU 0.9 A swap_gemini &
$S mlinh776 AS 0.1 A swap_gpt54 &
$S trungkiet AS 0.9 A swap_gpt54 &
$S foundnotkiet AU 0.1 A swap_gpt54 &
$S vkhoinguyen AU 0.9 A swap_gpt54 &
wait
