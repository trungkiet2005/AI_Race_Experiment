#!/bin/bash
# Collect one cell of docs/ijcai-round3-e1-rendering-plan-20261208.md on its declared identity.
# Usage: run_ijcai_e1_slice.sh IDENTITY STRATEGY RISK CONTEXT MAPPING
set -u
IDENT="$1"; STRAT="$2"; RISK="$3"; CTX="$4"; MAP="$5"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
POOL="$HOME/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py"
PLAN="docs/ijcai-round3-e1-rendering-plan-20261208.md"
TASK="ai-race-scripted-context-mapping"
M="claude-sonnet-5-default"
ROUTE="anthropic/claude-sonnet-5@default"
WORK="$REPO/results/_build/ijcai_revision/E1_${STRAT}_${RISK}_${CTX}_${MAP}_${IDENT}_$(date +%Y%m%d%H%M%S)"
mkdir -p "$WORK"; LOG="$WORK/log.txt"
exec > >(tee -a "$LOG") 2>&1
pool() { python3 "$POOL" run "$IDENT" -- "$@"; }
cd "$REPO" || exit 2
echo "== $(date -u +%FT%TZ) E1 $STRAT $RISK $CTX $MAP on $IDENT"
python3 scripts/bake_scripted_context_cell.py --strategy "$STRAT" --risk "$RISK" --context "$CTX" --mapping "$MAP" \
  --output "$WORK/ai_race_scripted_context_mapping.py" || exit 3
shasum -a 256 "$WORK/ai_race_scripted_context_mapping.py"
task_status() { pool b t status "$TASK" 2>&1 | awk '/^Status:/{print $2; exit}'; }
route_status() { pool b t status "$TASK" -m "$1" 2>&1 | awk -v m="$1" '$1==m{print $2; exit}'; }
OUT="$(pool b t push "$TASK" -f "$WORK/ai_race_scripted_context_mapping.py" 2>&1)"; echo "$OUT" | tail -5
echo "$OUT" | grep -q -i -E "exceeds your available quota|identity verification required" && { echo "PUSH_FAILED"; exit 4; }
ok=0
for i in $(seq 1 240); do
  s="$(task_status)"
  case "$s" in Completed) ok=1; break ;; Errored|Failed|ERRORED) break ;; esac
  sleep 60
done
[ "$ok" = 1 ] || { pool b t status "$TASK" 2>&1 | tail -20; echo "PUSH_FAILED"; exit 4; }
echo "== push validated $(date -u +%T)"
pool b t run "$TASK" -m "$M" 2>&1 | tail -3
for i in $(seq 1 360); do
  s="$(route_status "$M")"
  case "$s" in Running|Queued|Pending|"") sleep 60 ;; *) break ;; esac
done
echo "== route $M final status: ${s:-unknown} $(date -u +%T)"
DL="$WORK/dl_$M"; mkdir -p "$DL"
pool b t download "$TASK" -m "$M" -o "$DL" >/dev/null 2>&1 || { echo "DOWNLOAD_FAILED"; exit 5; }
python3 scripts/ingest_scripted_context_cell.py --download-root "$DL" --identity "$IDENT" --plan "$PLAN" \
  --expect-route "$ROUTE" || echo "INGEST_REFUSED"
echo "== done $(date -u +%FT%TZ)"
