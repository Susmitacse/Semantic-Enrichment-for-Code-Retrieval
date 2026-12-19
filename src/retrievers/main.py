import argparse
import os

from src.config import DEFAULT_EMBED_MODEL, ExperimentConfig
from src.runner import run_experiment
from src.utils.io_utils import ensure_dir


def map_retriever_name(retriever: str) -> str:
    if retriever == "sparse":
        return "bm25"
    return retriever


def map_backend_name(backend: str) -> str:
    if backend == "sparse":
        return "bm25"
    return backend


FIELD_REPRESENTATION_PREFIX = "field:"
FIELD_CODE_REPRESENTATION_PREFIX = "field_code:"


def map_representation_to_mode(retriever: str, representation: str) -> str:
    # Single-field-group ablations: field:<group> / field_code:<group>, where
    # <group> is a key under the dataset's field_groups in retrieval_fields.yaml.
    if retriever in ["dense", "sparse", "rrf_dense_sparse"]:
        if representation.startswith(FIELD_REPRESENTATION_PREFIX):
            return f"field_{representation[len(FIELD_REPRESENTATION_PREFIX):]}_only"
        if representation.startswith(FIELD_CODE_REPRESENTATION_PREFIX):
            return f"field_{representation[len(FIELD_CODE_REPRESENTATION_PREFIX):]}_plus_code"

    if retriever in ["dense", "sparse", "rrf_dense_sparse"]:
        mapping = {
            "metadata": "metadata_only",
            "metadata_tags": "metadata_only_with_tags",
            "metadata_no_queries": "metadata_only_no_queries",
            "code": "code_only",
            "metadata_code": "metadata_plus_code",
            "metadata_tags_code": "metadata_plus_code_with_tags",
            "doc2query": "doc2query_only",
            "doc2query_code": "doc2query_plus_code",
        }

    elif retriever == "rrf":
        mapping = {
            "metadata_code": "rrf_metadata_code",
            "metadata_tags_code": "rrf_metadata_tags_code",
            "doc2query_code": "rrf_doc2query_code",
        }

    else:
        raise ValueError(f"Unknown retriever: {retriever}")

    if representation not in mapping:
        valid = ", ".join(mapping.keys())
        raise ValueError(
            f"Representation '{representation}' is not valid for retriever '{retriever}'. "
            f"Valid options: {valid}"
        )

    return mapping[representation]




def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Standalone COIR metadata/code retrieval experiment."
    )

    parser.add_argument("--dataset", type=str, required=True)

    parser.add_argument(
        "--metadata_path",
        type=str,
        required=True,
        help="Path to existing enriched metadata JSONL file.",
    )

    parser.add_argument(
        "--encoder_model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help="Dense encoder model, e.g. intfloat/e5-base-v2.",
    )

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--cache_dir", type=str, default="cache")
    parser.add_argument("--results_dir", type=str, default="results")

    parser.add_argument(
        "--retriever",
        type=str,
        default="dense",
        choices=["dense", "sparse", "rrf", "rrf_dense_sparse", "hyde", "hyde_rrf_dense_sparse"],
        help=(
            "Retrieval algorithm: dense, sparse/BM25, "
            "rrf for metadata-code fusion, rrf_dense_sparse for dense+sparse fusion, "
            "hyde for Hypothetical Document Embeddings (--backend selects dense or "
            "sparse HyDE), or hyde_rrf_dense_sparse to fuse dense-HyDE with "
            "sparse-HyDE via RRF (requires generate_hyde.py to have been run first)." ),
    )

    parser.add_argument(
        "--hyde_cache_dir",
        type=str,
        default="data/generated/hyde",
        help="Only used with --retriever hyde. Directory of generate_hyde.py output.",
    )

    parser.add_argument(
        "--backend",
        type=str,
        default="dense",
        choices=["dense", "sparse"],
        help="Used with --retriever rrf or --retriever hyde. Selects dense or sparse backend.",
    )

    parser.add_argument(
        "--representation",
        nargs="+",
        default=["metadata", "metadata_code", "code"],
        help=(
            "Text representation to retrieve over: metadata, metadata_tags, "
            "metadata_no_queries, code, metadata_code, metadata_tags_code, "
            "doc2query, doc2query_code, or a single-field-group ablation "
            "field:<group> / field_code:<group> (groups are defined per dataset "
            "under field_groups in src/retrievers/configs/retrieval_fields.yaml)."
        ),
    )

    parser.add_argument("--no_faiss", action="store_true")

    parser.add_argument(
        "--no_per_query_timing",
        action="store_true",
        help="Faster, but does not compute p50/p95/p99 search latency.",
    )


    parser.add_argument(
    "--split",
    type=str,
    default="test",
    choices=["train", "test"],
    help=(
        "COIR split to use. Default is test. "
        "Use train to run retrieval on train queries/qrels for cross-encoder hard-negative mining."  ),
    )
    
    args = parser.parse_args()

    if not os.path.exists(args.metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {args.metadata_path}")

    ensure_dir(args.cache_dir)
    ensure_dir(args.results_dir)

    if args.retriever == "hyde":
        # HyDE has exactly one fixed mode (hypothetical code vs. the code_only
        # corpus index) -- --representation does not apply. Backend is baked
        # into the mode name so dense-HyDE and bm25-HyDE never collide on the
        # same output filename (the results filename doesn't otherwise encode
        # retriever/backend, only retrieval_mode + embed_model).
        mapped_modes = (
            ["hyde_code_only_bm25"] if args.backend == "sparse" else ["hyde_code_only"]
        )
    elif args.retriever == "hyde_rrf_dense_sparse":
        mapped_modes = ["hyde_code_only"]
    else:
        mapped_modes = [
            map_representation_to_mode(args.retriever, rep)
            for rep in args.representation
        ]

    return ExperimentConfig(
        dataset=args.dataset,
        metadata_path=args.metadata_path,
        retriever=map_retriever_name(args.retriever),
        backend=map_backend_name(args.backend),
        embed_model=args.encoder_model,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
        use_faiss=not args.no_faiss,
        measure_query_times=not args.no_per_query_timing,
        modes=mapped_modes,
        split=args.split,
        hyde_cache_dir=args.hyde_cache_dir,
    )


def main() -> None:
    config = parse_args()
    run_experiment(config)
