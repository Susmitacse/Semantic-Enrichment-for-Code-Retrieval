import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.config import DEFAULT_GEN_MODEL
from src.generation.json_parser import safe_json_parse
from src.generation.metadata_schema import normalize_generated_metadata
from src.generation.metadata_prompts import build_metadata_generation_prompt
from src.llms.llm_client import default_base_url, load_hf_causal_lm
from src.utils.cost_tracking import CostTracker
from src.utils.retry import DEFAULT_MAX_RETRIES, DEFAULT_RETRY_WAIT_SECONDS, call_with_retry


BACKENDS = ("hf", "vllm")


class APIGenerator:
    """
    backend="hf" (default): a Hugging Face transformers model run locally
      (GPU if available, otherwise CPU). The prompt is sent as one user turn
      through the model's chat template.
    backend="vllm": an OpenAI-compatible server with the Responses API, e.g.
      `vllm serve Qwen/Qwen2.5-Coder-14B-Instruct`. URL from $LLM_BASE_URL
      (default http://localhost:8000/v1), key from $OPENAI_API_KEY (any value
      for a local server).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_GEN_MODEL,
        backend: str = "hf",
        tokenizer_name: Optional[str] = None,
        hf_token_env: str = "HF_TOKEN",
    ):
        backend = backend.lower().strip()
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of: {', '.join(BACKENDS)}")

        self.backend = backend
        self.model_name = model_name
        self.client = None
        self.model = None
        self.tokenizer = None
        self.device = None

        if backend == "vllm":
            self.client = OpenAI(
                base_url=default_base_url(),
                api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY",
            )
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model, self.device = load_hf_causal_lm(model_name, hf_token_env)
            print(f"[generator] hf model loaded: {self.model_name} on {self.device}", flush=True)


def load_generator(
    model_name: str = DEFAULT_GEN_MODEL,
    backend: str = "hf",
    tokenizer_name: Optional[str] = None,
    hf_token_env: str = "HF_TOKEN",
):
    return APIGenerator(
        model_name=model_name,
        backend=backend,
        tokenizer_name=tokenizer_name,
        hf_token_env=hf_token_env,
    )


def _call_llm_hf(generator, prompt: str, max_new_tokens: int) -> str:
    import torch

    text = generator.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    inputs = generator.tokenizer(text, return_tensors="pt").to(generator.device)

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
    Single point through which every annotation call goes, so token usage and
    latency are recorded consistently.

    vllm backend: transient server errors (model cold start, rate limits,
    connection drops) are retried with a fixed backoff before giving up (see
    src/utils/retry.py). A document that still fails is written with a
    generation_error field and retried on the next resume (see load_done_ids in
    metadata_runner.py).
    """
    if generator.backend == "hf":
        return _call_llm_hf(generator, prompt, max_new_tokens)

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

    # vllm: one request per document in parallel; hf: one document at a time.
    workers = len(full_texts) if generator.backend == "vllm" else 1
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as executor:
        futures = [
            executor.submit(run_one, idx, full_text)
            for idx, full_text in enumerate(full_texts)
        ]

        for future in as_completed(futures):
            future.result()

    return results
