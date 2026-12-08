#!/bin/bash
# Runs the eight cells of docs/common-contract-gemini-gpt54-plan-20261209.md (with its Amendment 1) in parallel.
cd "$(dirname "$0")/.." || exit 2
export PLAN="docs/common-contract-gemini-gpt54-plan-20261209.md"
S=scripts/run_ijcai_revision_slice.sh
bash $S devivrejoie AS 0.1 A swap_gemini &
bash $S mlinhbng AS 0.9 A swap_gemini &
bash $S thinthinudng AU 0.1 A swap_gemini &
bash $S mlbang AU 0.9 A swap_gemini &
bash $S mlinh776 AS 0.1 A swap_gpt54 &
bash $S trungkiet AS 0.9 A swap_gpt54 &
bash $S foundnotkiet AU 0.1 A swap_gpt54 &
bash $S vkhoinguyen AU 0.9 A swap_gpt54 &
wait
