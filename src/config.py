from dataclasses import dataclass
from typing import List, Optional


DEFAULT_EMBED_MODEL = "intfloat/e5-base-v2"
# DEFAULT_GEN_MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"
DEFAULT_GEN_MODEL = "qwen-2.5-coder-14b-instruct"

@dataclass
class ExperimentConfig:
    dataset: str
    metadata_path: str
    retriever: str = "dense"
    backend: str = "dense"
    embed_model: str = DEFAULT_EMBED_MODEL
    batch_size: int = 32
    cache_dir: str = "cache"
    results_dir: str = "results"
    use_faiss: bool = True
    measure_query_times: bool = True
    modes: Optional[List[str]] = None
    split: str = "test"
    hyde_cache_dir: str = "data/generated/hyde"

    def __post_init__(self) -> None:
        if self.modes is None:
            self.modes = ["metadata_only", "metadata_plus_code"]
