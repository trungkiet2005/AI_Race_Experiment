#!/bin/bash
cd "$(dirname "$0")/.." || exit 2
export PLAN="docs/common-contract-gemini-gpt54-plan-20261209.md"
S=scripts/run_ijcai_revision_slice.sh
SKIP_PUSH=1 $S mlbang AU 0.9 A swap_gemini &
SKIP_PUSH=1 $S mlinh776 AS 0.1 A swap_gpt54 &
SKIP_PUSH=1 $S trungkiet AS 0.9 A swap_gpt54 &
SKIP_PUSH=1 $S foundnotkiet AU 0.1 A swap_gpt54 &
SKIP_PUSH=1 $S vkhoinguyen AU 0.9 A swap_gpt54 &
$S devivrejoie AS 0.1 A swap_gemini &
$S mlinhbng AS 0.9 A swap_gemini &
$S thinthinudng AU 0.1 A swap_gemini &
wait
