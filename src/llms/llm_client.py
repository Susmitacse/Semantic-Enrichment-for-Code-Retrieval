"""
LLM client for pointwise yes/no reranking.

Each (query, document) prompt is scored as

    score = P(yes) / (P(yes) + P(no))

from the model's distribution over the next token. P(yes) sums the probability
of every token that reads "yes" once whitespace is stripped and case lowered
(" yes", "Yes", ...); likewise for "no".

Backends:
  hf    : a Hugging Face transformers model run locally (default). The
          next-token distribution is read from the logits over the whole
          vocabulary; prompts are scored in batches of --batch_size.
  vllm  : any OpenAI-compatible /v1/completions server that returns token
          log-probabilities, e.g. `vllm serve <model>`. The distribution is
          read from the top --top_logprobs tokens; --batch_size requests run
          in parallel.

The reranker calls score_yes_batch(prompts, batch_size) for hf and
score_one(prompt) from its own thread pool for vllm.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from transformers import AutoTokenizer

from src.utils.cost_tracking import CostTracker
from src.utils.retry import call_with_retry

BACKENDS = ("hf", "vllm")
DEFAULT_BASE_URL = "http://localhost:8000/v1"


def default_base_url() -> str:
    """$LLM_BASE_URL, else a local vLLM server."""
    return os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)


def load_hf_causal_lm(model_name: str, hf_token_env: str = "HF_TOKEN"):
    """A Hugging Face causal LM on the GPU if there is one (bf16/fp16), else the CPU (fp32)."""
    import torch
    from transformers import AutoModelForCausalLM

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device, dtype = "cpu", torch.float32

    kwargs: Dict[str, Any] = {"trust_remote_code": True, "dtype": dtype}
    token = os.environ.get(hf_token_env) or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    if token:
        kwargs["token"] = token
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.to(device)
    model.eval()
    return model, device


class PointwiseLLMClient:
    def __init__(
        self,
        backend: str,
        model_name: str,
        tokenizer_name: Optional[str] = None,
        max_input_tokens: int = 8192,
        request_timeout: float = 120.0,
        # vllm backend
        base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        top_logprobs: int = 20,
        # hf backend
        hf_token_env: str = "HF_TOKEN",
        # token usage / latency per call (vllm backend: the server reports usage)
        cost_tracker: Optional[CostTracker] = None,
        cost_tag: str = "rerank_pointwise",
    ):
        backend = backend.lower().strip()
        if backend not in BACKENDS:
            raise ValueError(f"--llm_backend must be one of: {', '.join(BACKENDS)}")

        self.backend = backend
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.max_input_tokens = max_input_tokens
        self.request_timeout = request_timeout
        self.base_url = base_url or default_base_url()
        self.api_key_env = api_key_env
        self.top_logprobs = top_logprobs
        self.cost_tracker = cost_tracker
        self.cost_tag = cost_tag

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, trust_remote_code=True)
        # Batches are left-padded, so the last position of every row is the
        # prompt's last token.
        self.tokenizer.truncation_side = "left"
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.client = None
        self.model = None
        self.device = None
        if self.backend == "vllm":
            from openai import OpenAI

            # A local vLLM server accepts any key; a hosted endpoint needs a real one.
            api_key = os.environ.get(self.api_key_env) or "EMPTY"
            self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=self.request_timeout)
        else:
            self.model, self.device = load_hf_causal_lm(self.model_name, hf_token_env)
            self.yes_ids, self.no_ids = self._yes_no_token_ids()

        print(f"[llm_client] backend={self.backend}", flush=True)
        print(f"[llm_client] model={self.model_name}", flush=True)
        print(f"[llm_client] tokenizer={self.tokenizer_name}", flush=True)
        print(f"[llm_client] max_input_tokens={self.max_input_tokens}", flush=True)
        if self.backend == "vllm":
            print(f"[llm_client] base_url={self.base_url} top_logprobs={self.top_logprobs}", flush=True)
        else:
            print(f"[llm_client] device={self.device} yes_tokens={len(self.yes_ids)} "
                  f"no_tokens={len(self.no_ids)}", flush=True)

    # --------------------------------------------------------------- helpers

    def _yes_no_token_ids(self):
        yes_ids, no_ids = [], []
        for token_id in range(len(self.tokenizer)):
            text = self.tokenizer.decode([token_id]).strip().lower()
            if text == "yes":
                yes_ids.append(token_id)
            elif text == "no":
                no_ids.append(token_id)
        if not yes_ids or not no_ids:
            raise RuntimeError(f"The tokenizer of {self.tokenizer_name} has no 'yes' / 'no' tokens.")
        return yes_ids, no_ids

    def _truncate_prompt(self, prompt: str) -> str:
        """Round-trip through the tokenizer, cut to max_input_tokens."""
        encoded = self.tokenizer(prompt, truncation=True, max_length=self.max_input_tokens, return_tensors=None)
        return self.tokenizer.decode(encoded["input_ids"], skip_special_tokens=True)

    @staticmethod
    def _logsumexp(values: List[float]) -> float:
        m = max(values)
        return m + math.log(sum(math.exp(v - m) for v in values))

    # ------------------------------------------------------------ vllm backend

    def score_one(self, prompt: str, truncate: bool = True) -> float:
        """One prompt through the vllm backend. truncate=False when the caller
        already applied _truncate_prompt (the fast tokenizer is not thread-safe,
        so threaded callers truncate on the main thread)."""
        if self.backend != "vllm":
            return self.score_yes_batch([prompt], batch_size=1)[0]
        if truncate:
            prompt = self._truncate_prompt(prompt)

        def _do_call() -> Any:
            with CostTracker.time_call() as timer:
                response = self.client.completions.create(
                    model=self.model_name, prompt=prompt, temperature=0.0, max_tokens=1,
                    logprobs=self.top_logprobs,
                )
            if self.cost_tracker is not None:
                self.cost_tracker.record_completions_api_call(
                    response=response, elapsed_seconds=timer.elapsed_seconds, tag=self.cost_tag)
            return response

        choice = call_with_retry(_do_call, call_tag=self.cost_tag).choices[0]
        if choice.logprobs is None or not choice.logprobs.top_logprobs:
            raise RuntimeError(f"The server returned no logprobs. Generated text: {choice.text!r}")

        top: Dict[str, float] = choice.logprobs.top_logprobs[0]
        yes = [float(lp) for tok, lp in top.items() if str(tok).strip().lower() == "yes"]
        no = [float(lp) for tok, lp in top.items() if str(tok).strip().lower() == "no"]
        if not yes or not no:
            raise RuntimeError(
                f"'yes' or 'no' is not among the top {self.top_logprobs} tokens (raise --top_logprobs). "
                f"Generated text: {choice.text!r}; top tokens: {top}")
        p_yes, p_no = math.exp(self._logsumexp(yes)), math.exp(self._logsumexp(no))
        return float(p_yes / (p_yes + p_no))

    # -------------------------------------------------------------- hf backend

    def _score_batch_hf(self, prompts: List[str]) -> List[float]:
        import torch

        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_input_tokens,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(logprobs[:, self.yes_ids], dim=-1)
        no = torch.logsumexp(logprobs[:, self.no_ids], dim=-1)
        return torch.sigmoid(yes - no).tolist()  # = P(yes) / (P(yes) + P(no))

    # ------------------------------------------------------------------- API

    def score_yes_batch(self, prompts: List[str], batch_size: int) -> List[float]:
        """Scores in the order of prompts. batch_size = prompts per forward
        pass (hf) or parallel requests (vllm)."""
        if not prompts:
            return []
        prompts = [self._truncate_prompt(p) for p in prompts]
        batch_size = max(int(batch_size), 1)

        if self.backend == "hf":
            scores: List[float] = []
            for start in range(0, len(prompts), batch_size):
                scores += self._score_batch_hf(prompts[start:start + batch_size])
            return scores

        scores = [0.0] * len(prompts)

        def run_one(idx: int, prompt: str) -> None:
            scores[idx] = self.score_one(prompt, truncate=False)

        with ThreadPoolExecutor(max_workers=min(batch_size, len(prompts))) as executor:
            for future in as_completed([executor.submit(run_one, i, p) for i, p in enumerate(prompts)]):
                future.result()
        return scores
