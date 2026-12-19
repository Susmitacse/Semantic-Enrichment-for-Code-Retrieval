import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.config import DEFAULT_GEN_MODEL
from src.generation.json_parser import safe_json_parse
from src.generation.metadata_schema import normalize_generated_metadata
from src.generation.metadata_prompts import build_metadata_generation_prompt
from src.baselines.doc2query_prompt_loader import build_doc2query_generation_prompt
from src.baselines.hyde_prompt_loader import build_hyde_generation_prompt
from src.utils.cost_tracking import CostTracker
from src.utils.retry import DEFAULT_MAX_RETRIES, DEFAULT_RETRY_WAIT_SECONDS, call_with_retry


class APIGenerator:
    """
    backend="ida" (default): IDA/vLLM OpenAI-compatible endpoint, requires
      IDA_LLM_API_KEY.
    backend="local_hf": a locally-downloaded Hugging Face transformers model,
      run with model.generate() -- no API key/cost, works offline once the
      model is cached. Uses GPU if available, otherwise CPU.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_GEN_MODEL,
        backend: str = "ida",
        tokenizer_name: Optional[str] = None,
        hf_token_env: str = "HF_TOKEN",
    ):
        backend = backend.lower().strip()
        if backend not in {"ida", "local_hf"}:
            raise ValueError("backend must be 'ida' or 'local_hf'")

        self.backend = backend
        self.model_name = model_name
        self.client = None
        self.model = None
        self.tokenizer = None
        self.device = None

        if backend == "ida":
            self.client = OpenAI(
                base_url="http://api.llm.apps.os.dcs.gla.ac.uk/v1",
                api_key=os.environ["IDA_LLM_API_KEY"],
            )
        else:
            self._init_local_hf(tokenizer_name or model_name, hf_token_env)

    def _init_local_hf(self, tokenizer_name: str, hf_token_env: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get(hf_token_env) or os.environ.get("HUGGINGFACEHUB_API_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        model_kwargs = {"trust_remote_code": True, "dtype": dtype}
        if token:
            model_kwargs["token"] = token

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        self.model.to(self.device)
        self.model.eval()

        print(f"[generator] local_hf model loaded: {self.model_name} on {self.device}", flush=True)


def load_generator(
    model_name: str = DEFAULT_GEN_MODEL,
    backend: str = "ida",
    tokenizer_name: Optional[str] = None,
    hf_token_env: str = "HF_TOKEN",
):
    return APIGenerator(
        model_name=model_name,
        backend=backend,
        tokenizer_name=tokenizer_name,
        hf_token_env=hf_token_env,
    )


def _call_llm_local_hf(generator, prompt: str, max_new_tokens: int) -> str:
    import torch

    inputs = generator.tokenizer(prompt, return_tensors="pt").to(generator.device)

    with torch.no_grad():
        outputs = generator.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=generator.tokenizer.pad_token_id,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return generator.tokenizer.decode(generated_ids, skip_special_tokens=True)


def _call_llm_raw(
    generator,
    prompt: str,
    max_new_tokens: int,
    cost_tracker: Optional[CostTracker] = None,
    call_tag: str = "",
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_wait_seconds: float = DEFAULT_RETRY_WAIT_SECONDS,
) -> str:
    """
    Single instrumentation point for every generation LLM call (metadata,
    doc2query, HyDE). Any future generation function should route through here
    so token usage/latency is recorded consistently.

    Retries on transient errors (IDA model cold-start 503s, rate limits,
    connection hiccups) with a fixed backoff before giving up -- see
    src/utils/retry.py. Without this, a single cold-start mid-batch used to
    permanently fail that doc (see load_done_ids/purge_error_records in
    metadata_runner.py for the other half of this fix -- a failed doc is
    still retryable on a later resume, but retrying in-process first means
    far fewer docs ever need that). Retry logic only applies to backend="ida"
    -- a local model has no transient-network-error failure mode to retry.
    """
    if generator.backend == "local_hf":
        return _call_llm_local_hf(generator, prompt, max_new_tokens)

    def _do_call() -> Any:
        with CostTracker.time_call() as call_timer:
            result = generator.client.responses.create(
                model=generator.model_name,
                input=prompt,
                max_output_tokens=max_new_tokens,
            )

        if cost_tracker is not None:
            cost_tracker.record_responses_api_call(
                response=result,
                elapsed_seconds=call_timer.elapsed_seconds,
                tag=call_tag,
            )

        return result

    result = call_with_retry(
        _do_call,
        call_tag=call_tag,
        max_retries=max_retries,
        retry_wait_seconds=retry_wait_seconds,
    )
    return result.output_text


def _call_llm_and_parse_json(
    generator,
    prompt: str,
    max_new_tokens: int,
    cost_tracker: Optional[CostTracker] = None,
    call_tag: str = "",
) -> Dict[str, Any]:
    raw = _call_llm_raw(
        generator=generator,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        cost_tracker=cost_tracker,
        call_tag=call_tag,
    )
    return safe_json_parse(raw)


def _strip_code_fences(text: str) -> str:
    text = (text or "").strip()

    if not text.startswith("```"):
        return text

    lines = text.splitlines()

    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]

    return "\n".join(lines).strip()


def generate_metadata(
    generator,
    full_text: str,
    max_input_chars: int,
    max_new_tokens: int,
    task_type: str = "text_to_code",
    dataset: str = "",
    cost_tracker: Optional[CostTracker] = None,
) -> Dict[str, Any]:
    if max_input_chars is not None and max_input_chars > 0:
        model_input_text = full_text[:max_input_chars]
    else:
        model_input_text = full_text

    prompt = build_metadata_generation_prompt(
        doc_text=model_input_text,
        task_type=task_type,
        dataset=dataset,
    )

    metadata = _call_llm_and_parse_json(
        generator=generator,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        cost_tracker=cost_tracker,
        call_tag="metadata",
    )

    return normalize_generated_metadata(metadata, task_type=task_type)


def generate_metadata_batch(
    generator,
    full_texts: List[str],
    max_input_chars: int,
    max_new_tokens: int,
    task_type: str = "text_to_code",
    dataset: str = "",
    cost_tracker: Optional[CostTracker] = None,
):
    results = [None] * len(full_texts)

    def run_one(idx: int, full_text: str):
        try:
            results[idx] = generate_metadata(
                generator=generator,
                full_text=full_text,
                max_input_chars=max_input_chars,
                max_new_tokens=max_new_tokens,
                task_type=task_type,
                dataset=dataset,
                cost_tracker=cost_tracker,
            )
        except Exception as e:
            results[idx] = {
                "generation_error": str(e)
            }

    with ThreadPoolExecutor(max_workers=len(full_texts)) as executor:
        futures = [
            executor.submit(run_one, idx, full_text)
            for idx, full_text in enumerate(full_texts)
        ]

        for future in as_completed(futures):
            future.result()

    return results


def generate_doc2query(
    generator,
    full_text: str,
    max_input_chars: int,
    max_new_tokens: int,
    task_type: str = "text_to_code",
    dataset: str = "",
    cost_tracker: Optional[CostTracker] = None,
) -> Dict[str, Any]:
    """
    Generate Doc2Query-style pseudo-queries for one corpus document.

    Returns the parsed JSON, expected to be shaped:
        {"doc2query": {"queries": [q1, q2, q3, q4, q5]}}
    """
    if max_input_chars is not None and max_input_chars > 0:
        model_input_text = full_text[:max_input_chars]
    else:
        model_input_text = full_text

    prompt = build_doc2query_generation_prompt(
        doc_text=model_input_text,
        task_type=task_type,
        dataset=dataset,
    )

    return _call_llm_and_parse_json(
        generator=generator,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        cost_tracker=cost_tracker,
        call_tag="doc2query",
    )


def generate_doc2query_batch(
    generator,
    full_texts: List[str],
    max_input_chars: int,
    max_new_tokens: int,
    task_type: str = "text_to_code",
    dataset: str = "",
    cost_tracker: Optional[CostTracker] = None,
):
    results = [None] * len(full_texts)

    def run_one(idx: int, full_text: str):
        try:
            results[idx] = generate_doc2query(
                generator=generator,
                full_text=full_text,
                max_input_chars=max_input_chars,
                max_new_tokens=max_new_tokens,
                task_type=task_type,
                dataset=dataset,
                cost_tracker=cost_tracker,
            )
        except Exception as e:
            results[idx] = {
                "generation_error": str(e)
            }

    with ThreadPoolExecutor(max_workers=len(full_texts)) as executor:
        futures = [
            executor.submit(run_one, idx, full_text)
            for idx, full_text in enumerate(full_texts)
        ]

        for future in as_completed(futures):
            future.result()

    return results

def generate_hyde_code(
    generator,
    query_text: str,
    max_new_tokens: int,
    task_type: str = "text_to_code",
    dataset: str = "",
    cost_tracker: Optional[CostTracker] = None,
) -> str:
    """
    Generate one HyDE hypothetical document (plausible code/SQL) for a query.

    Unlike metadata/doc2query generation, this is query-side (input is the
    search query, not a corpus document) and the output is plain code/SQL text,
    not structured JSON -- wrapping code in JSON risks escaping/mangling it.
    """
    prompt = build_hyde_generation_prompt(
        query_text=query_text,
        task_type=task_type,
        dataset=dataset,
    )

    raw = _call_llm_raw(
        generator=generator,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        cost_tracker=cost_tracker,
        call_tag="hyde",
    )

    return _strip_code_fences(raw)


def generate_hyde_code_batch(
    generator,
    query_texts: List[str],
    max_new_tokens: int,
    task_type: str = "text_to_code",
    dataset: str = "",
    cost_tracker: Optional[CostTracker] = None,
) -> List[str]:
    results: List[str] = [""] * len(query_texts)

    def run_one(idx: int, query_text: str):
        try:
            results[idx] = generate_hyde_code(
                generator=generator,
                query_text=query_text,
                max_new_tokens=max_new_tokens,
                task_type=task_type,
                dataset=dataset,
                cost_tracker=cost_tracker,
            )
        except Exception as e:
            results[idx] = ""
            print(f"[hyde] generation failed: {repr(e)}")

    with ThreadPoolExecutor(max_workers=len(query_texts)) as executor:
        futures = [
            executor.submit(run_one, idx, query_text)
            for idx, query_text in enumerate(query_texts)
        ]

        for future in as_completed(futures):
            future.result()

    return results
