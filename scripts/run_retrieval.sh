#!/usr/bin/env bash
# First-stage retrieval: every retriever x document representation.
#
#   bash scripts/run_retrieval.sh                      # both datasets, all 5 retrievers
#   DATASETS="apps" RETRIEVERS="bm25" bash scripts/run_retrieval.sh
#
# Writes runs/retrieval/<dataset>/<retriever>/<dataset>_<mode>_..._{ranked_results,metrics}.json
# Dense retrievers need a GPU; BM25 runs on a CPU in a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=${DATASETS:-"apps synthetic-text2sql"}
RETRIEVERS=${RETRIEVERS:-"e5-base bge-m3 jina-code coderankembed bm25"}
BATCH_SIZE=${BATCH_SIZE:-32}
RUNS_DIR=${RUNS_DIR:-runs}
CACHE_DIR=${CACHE_DIR:-cache}

declare -A MODEL=(
  [e5-base]=intfloat/e5-base-v2
  [bge-m3]=BAAI/bge-m3
  [jina-code]=jinaai/jina-code-embeddings-0.5b
  [coderankembed]=nomic-ai/CodeRankEmbed
  [bm25]=intfloat/e5-base-v2   # unused by BM25; only appears in the file names
)
# Single-field groups (src/retrievers/configs/retrieval_fields.yaml) (one description field at a time)
declare -A FIELDS=(
  [apps]="what_it_does input_output query_variants tags"
  [synthetic-text2sql]="what_it_does query_variants database_elements operation_tags"
)

for ds in $DATASETS; do
  meta=data/${ds}_enriched_metadata.jsonl
  [ -f "$meta" ] || { echo "Missing $meta: run 'gunzip -k data/*.jsonl.gz' first"; exit 1; }
  reps="code metadata metadata_tags metadata_code metadata_tags_code"
  for f in ${FIELDS[$ds]}; do reps="$reps field:$f field_code:$f"; done

  for r in $RETRIEVERS; do
    out=$RUNS_DIR/retrieval/$ds/$r
    if [ "$r" = bm25 ]; then kind=sparse; else kind=dense; fi
    echo "=== $ds / $r ==="
    # single representations (C, D, DT, DC, DTC, field-only, field+code)
    python retrieve.py --dataset "$ds" --metadata_path "$meta" \
      --encoder_model "${MODEL[$r]}" --retriever "$kind" \
      --representation $reps \
      --batch_size "$BATCH_SIZE" --cache_dir "$CACHE_DIR" --results_dir "$out"
    # reciprocal-rank fusion of the code and the description rankings
    python retrieve.py --dataset "$ds" --metadata_path "$meta" \
      --encoder_model "${MODEL[$r]}" --retriever rrf --backend "$kind" \
      --representation metadata_code metadata_tags_code \
      --batch_size "$BATCH_SIZE" --cache_dir "$CACHE_DIR" --results_dir "$out"
  done
done
