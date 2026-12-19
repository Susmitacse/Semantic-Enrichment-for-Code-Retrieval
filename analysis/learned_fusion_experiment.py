"""
Learned score fusion vs. Reciprocal Rank Fusion (RRF), dense + sparse.

RRF fuses two rankings using only rank position (1/(k+rank)), discarding the
actual score magnitude/confidence of either retriever. This experiment tests
whether a small model trained on the raw scores (not just ranks) does better.

Methodology note: this uses a query-level train/eval split of the existing
test-split queries (no new retrieval was run for a proper COIR train split),
since dense+sparse scores for the test split were already on disk. This is a
quick prototype, not a rigorous held-out evaluation -- rerun on a real train
split (--split train) before trusting these numbers for anything beyond
"is this idea worth pursuing further."

Usage:
    python analysis/learned_fusion_experiment.py --dataset apps
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coir.data_loader import get_tasks
from coir.beir.retrieval.evaluation import EvaluateRetrieval

from src.retrievers.rrf_retriever import reciprocal_rank_fusion


def load_json(path: str) -> Dict[str, Dict[str, float]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def keep_top_k(results: Dict[str, Dict[str, float]], top_k: int) -> Dict[str, Dict[str, float]]:
    """
    Saved ranked_results.json files hold far more than top_k candidates per
    query (e.g. 1000, to support NDCG@1000/Recall@1000 evaluation elsewhere).
    Truncate to the intended candidate-pool size before building features --
    without this, feature-building blows up to ~1000+ candidates/query
    instead of the intended top_k, which is what crashed the first run.
    """
    trimmed: Dict[str, Dict[str, float]] = {}
    for qid, doc_scores in results.items():
        ranked = sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)
        trimmed[qid] = dict(ranked[:top_k])
    return trimmed


def build_features(
    qid: str,
    dense_results: Dict[str, Dict[str, float]],
    sparse_results: Dict[str, Dict[str, float]],
    top_k: int,
) -> Tuple[List[str], np.ndarray]:
    """
    Build one feature row per candidate doc for this query.
    Features: [dense_score, dense_rank, sparse_score, sparse_rank, in_dense, in_sparse]
    Missing-from-one-list candidates get score=0, rank=top_k+1 (worst possible rank).
    """
    dense_doc_scores = dense_results.get(qid, {})
    sparse_doc_scores = sparse_results.get(qid, {})

    dense_ranked = sorted(dense_doc_scores.items(), key=lambda x: x[1], reverse=True)
    sparse_ranked = sorted(sparse_doc_scores.items(), key=lambda x: x[1], reverse=True)

    dense_rank_map = {doc_id: rank for rank, (doc_id, _) in enumerate(dense_ranked, start=1)}
    sparse_rank_map = {doc_id: rank for rank, (doc_id, _) in enumerate(sparse_ranked, start=1)}

    worst_rank = top_k + 1
    candidate_ids = sorted(set(dense_doc_scores) | set(sparse_doc_scores))

    rows = []
    for doc_id in candidate_ids:
        dense_score = dense_doc_scores.get(doc_id, 0.0)
        sparse_score = sparse_doc_scores.get(doc_id, 0.0)
        dense_rank = dense_rank_map.get(doc_id, worst_rank)
        sparse_rank = sparse_rank_map.get(doc_id, worst_rank)
        in_dense = 1.0 if doc_id in dense_doc_scores else 0.0
        in_sparse = 1.0 if doc_id in sparse_doc_scores else 0.0
        rows.append([dense_score, dense_rank, sparse_score, sparse_rank, in_dense, in_sparse])

    return candidate_ids, np.array(rows, dtype=np.float64)


def build_dataset(
    query_ids: List[str],
    dense_results: Dict[str, Dict[str, float]],
    sparse_results: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    all_features = []
    all_labels = []

    for qid in query_ids:
        candidate_ids, features = build_features(qid, dense_results, sparse_results, top_k)
        if len(candidate_ids) == 0:
            continue
        relevant = qrels.get(qid, {})
        labels = np.array([1.0 if relevant.get(doc_id, 0) > 0 else 0.0 for doc_id in candidate_ids])
        all_features.append(features)
        all_labels.append(labels)

    return np.vstack(all_features), np.concatenate(all_labels)


def score_with_model(
    model,
    query_ids: List[str],
    dense_results: Dict[str, Dict[str, float]],
    sparse_results: Dict[str, Dict[str, float]],
    top_k: int,
    top_k_out: int,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    for qid in query_ids:
        candidate_ids, features = build_features(qid, dense_results, sparse_results, top_k)
        if len(candidate_ids) == 0:
            results[qid] = {}
            continue
        scores = model.predict_proba(features)[:, 1]
        ranked = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)
        results[qid] = {doc_id: float(score) for doc_id, score in ranked[:top_k_out]}
    return results


def score_with_rrf(
    query_ids: List[str],
    dense_results: Dict[str, Dict[str, float]],
    sparse_results: Dict[str, Dict[str, float]],
    top_k_out: int,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    for qid in query_ids:
        fused = reciprocal_rank_fusion(
            rankings=[dense_results.get(qid, {}), sparse_results.get(qid, {})],
            top_k=top_k_out,
        )
        results[qid] = fused
    return results


def restrict(results: Dict[str, Dict[str, float]], query_ids: List[str]) -> Dict[str, Dict[str, float]]:
    return {qid: results[qid] for qid in query_ids if qid in results}


def print_metrics(name: str, ndcg: dict, recall: dict) -> None:
    print(f"{name:<20} NDCG@10={ndcg.get('NDCG@10', 0):.5f}  NDCG@3={ndcg.get('NDCG@3', 0):.5f}  "
          f"Recall@100={recall.get('Recall@100', 0):.5f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Learned score fusion vs RRF, dense+sparse.")
    parser.add_argument("--dataset", type=str, default="apps")
    parser.add_argument(
        "--dense_results",
        type=str,
        default="retrieval_results/apps/e5-base/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json",
    )
    parser.add_argument(
        "--sparse_results",
        type=str,
        default="retrieval_results/apps/sparse/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json",
    )
    parser.add_argument("--top_k", type=int, default=100, help="Top-k candidates already saved per query.")
    parser.add_argument("--top_k_out", type=int, default=100)
    parser.add_argument("--train_frac", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[learned_fusion] dataset={args.dataset}", flush=True)
    print(f"[learned_fusion] dense_results={args.dense_results}", flush=True)
    print(f"[learned_fusion] sparse_results={args.sparse_results}", flush=True)

    tasks = get_tasks(tasks=[args.dataset])
    corpus, queries, qrels = tasks[args.dataset]

    dense_results = keep_top_k(load_json(args.dense_results), args.top_k)
    sparse_results = keep_top_k(load_json(args.sparse_results), args.top_k)

    query_ids = [qid for qid in queries.keys() if qid in dense_results and qid in sparse_results]
    print(f"[learned_fusion] usable queries={len(query_ids)}", flush=True)

    random.seed(args.seed)
    shuffled = query_ids[:]
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * args.train_frac)
    train_qids = shuffled[:split_idx]
    eval_qids = shuffled[split_idx:]
    print(f"[learned_fusion] train_queries={len(train_qids)} eval_queries={len(eval_qids)}", flush=True)

    X_train, y_train = build_dataset(train_qids, dense_results, sparse_results, qrels, args.top_k)
    print(f"[learned_fusion] train rows={X_train.shape[0]} positive_rate={y_train.mean():.4f}", flush=True)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train, y_train)

    gbdt = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=args.seed)
    gbdt.fit(X_train, y_train)

    eval_qrels = {qid: qrels[qid] for qid in eval_qids if qid in qrels}
    evaluator = EvaluateRetrieval()

    dense_eval = restrict(dense_results, eval_qids)
    sparse_eval = restrict(sparse_results, eval_qids)
    rrf_eval = score_with_rrf(eval_qids, dense_results, sparse_results, args.top_k_out)
    logreg_eval = score_with_model(logreg, eval_qids, dense_results, sparse_results, args.top_k, args.top_k_out)
    gbdt_eval = score_with_model(gbdt, eval_qids, dense_results, sparse_results, args.top_k, args.top_k_out)

    print("\n=== RESULTS (held-out eval fold) ===", flush=True)
    for name, results in [
        ("dense_only", dense_eval),
        ("sparse_only (BM25)", sparse_eval),
        ("RRF (dense+sparse)", rrf_eval),
        ("learned_fusion (logreg)", logreg_eval),
        ("learned_fusion (gbdt)", gbdt_eval),
    ]:
        ndcg, map_, recall, precision = evaluator.evaluate(eval_qrels, results, evaluator.k_values)
        print_metrics(name, ndcg, recall)

    print("\n=== Feature importances (GBDT) ===", flush=True)
    feature_names = ["dense_score", "dense_rank", "sparse_score", "sparse_rank", "in_dense", "in_sparse"]
    for name, importance in sorted(zip(feature_names, gbdt.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:<15} {importance:.4f}", flush=True)


if __name__ == "__main__":
    main()
