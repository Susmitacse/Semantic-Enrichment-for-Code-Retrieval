"""
Unified LLM client for pointwise yes/no reranking.

Supported backends:
  ida       : IDA/vLLM OpenAI-compatible completion endpoint with Yes/No logprob scoring
  local_hf  : Local Hugging Face transformers model.generate, generated yes/no scoring
  hf_text   : Hugging Face Inference API text_generation, generated yes/no scoring
  hf_chat   : Hugging Face Inference Providers chat completion, generated yes/no scoring

The reranker should call only:
  client.score_yes_batch(prompts, batch_size)

So the rest of the reranking code does not need to know whether the LLM comes
from IDA or Hugging Face.
"""

import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from transformers import AutoTokenizer

from src.utils.cost_tracking import CostTracker
from src.utils.retry import call_with_retry


DEFAULT_IDA_BASE_URL = "http://api.llm.apps.os.dcs.gla.ac.uk/v1"


class PointwiseLLMClient:
    def __init__(
        self,
        backend: str,
        model_name: str,
        tokenizer_name: Optional[str] = None,
        max_input_tokens: int = 8192,
        max_new_tokens: int = 3,
        request_timeout: float = 120.0,
        # IDA options
        ida_base_url: str = DEFAULT_IDA_BASE_URL,
        ida_api_key_env: str = "IDA_LLM_API_KEY",
        top_logprobs: int = 20,
        # HF options
        hf_token_env: str = "HF_TOKEN",
        hf_provider: str = "auto",
        # Cost/usage tracking (currently only wired up for backend="ida", which
        # is the only backend that reliably returns token usage).
        cost_tracker: Optional[CostTracker] = None,
        cost_tag: str = "rerank_pointwise",
    ):
        self.cost_tracker = cost_tracker
        self.cost_tag = cost_tag
        backend = backend.lower().strip()
        # Accept hf_local as an alias because it is easy to type by mistake.
        if backend == "hf_local":
            backend = "local_hf"

        if backend not in {"ida", "local_hf", "hf_text", "hf_chat"}:
            raise ValueError("--llm_backend must be one of: ida, local_hf, hf_local, hf_text, hf_chat")

        self.backend = backend
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.request_timeout = request_timeout
        self.ida_base_url = ida_base_url
        self.ida_api_key_env = ida_api_key_env
        self.top_logprobs = top_logprobs
        self.hf_token_env = hf_token_env
        self.hf_provider = hf_provider

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, trust_remote_code=True)
        # Decoder-only models (Qwen, Llama, StarCoder, etc.) must use left padding
        # for batched generation. Otherwise transformers repeatedly warns:
        # "A decoder-only architecture is being used, but right-padding was detected".
        self.tokenizer.truncation_side = "left"
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.client = None
        self.model = None
        self.device = None
        if self.backend == "ida":
            self._init_ida_client()
        elif self.backend == "local_hf":
            self._init_local_hf_model()
        elif self.backend in {"hf_text", "hf_chat"}:
            self._init_hf_client()

        print(f"[llm_client] backend={self.backend}", flush=True)
        print(f"[llm_client] model={self.model_name}", flush=True)
        print(f"[llm_client] tokenizer={self.tokenizer_name}", flush=True)
        print(f"[llm_client] max_input_tokens={self.max_input_tokens}", flush=True)
        print(f"[llm_client] max_new_tokens={self.max_new_tokens}", flush=True)
        print(f"[llm_client] tokenizer_padding_side={self.tokenizer.padding_side}", flush=True)
        if self.backend == "ida":
            print(f"[llm_client] ida_base_url={self.ida_base_url}", flush=True)
            print(f"[llm_client] scoring=yes_no_logprob", flush=True)
        elif self.backend == "local_hf":
            print(f"[llm_client] device={self.device}", flush=True)
            print(f"[llm_client] scoring=generated_yes_no_binary", flush=True)
            print(f"[llm_client] api_provider=None (local transformers inference)", flush=True)
        else:
            print(f"[llm_client] hf_provider={self.hf_provider}", flush=True)
            print(f"[llm_client] scoring=generated_yes_no_binary", flush=True)

    def _init_ida_client(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Please install openai for --llm_backend ida: pip install openai") from exc

        api_key = os.environ.get(self.ida_api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Missing IDA API key. Please run:\nexport {self.ida_api_key_env}='your_key_here'"
            )

        self.client = OpenAI(
            base_url=self.ida_base_url,
            api_key=api_key,
            timeout=self.request_timeout,
        )


    def _init_local_hf_model(self) -> None:
        """Load a Hugging Face causal LM locally with transformers.

        This does not use Hugging Face Inference Providers and does not consume
        HF hosted-inference credits. The token is only used if the model is gated
        or not already cached.
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "Please install torch and transformers for --llm_backend local_hf."
            ) from exc

        token = os.environ.get(self.hf_token_env) or os.environ.get("HUGGINGFACEHUB_API_TOKEN")

        if torch.cuda.is_available():
            self.device = "cuda"
            dtype = torch.float16
        else:
            self.device = "cpu"
            dtype = torch.float32

        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": dtype,
        }
        if token:
            model_kwargs["token"] = token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs,
        )
        self.model.to(self.device)
        self.model.eval()

    def _init_hf_client(self) -> None:
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise ImportError(
                "Please install huggingface_hub for HF API: pip install -U huggingface_hub"
            ) from exc

        token = os.environ.get(self.hf_token_env) or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        if not token:
            raise EnvironmentError(
                f"Missing Hugging Face token. Please run one of:\n"
                f"export {self.hf_token_env}='hf_...'\n"
                f"export HUGGINGFACEHUB_API_TOKEN='hf_...'"
            )

        # For provider-backed chat models, keep model in the request call.
        # For plain text-generation models, setting model here is also supported.
        if self.hf_provider and self.hf_provider != "auto":
            try:
                self.client = InferenceClient(
                    provider=self.hf_provider,
                    api_key=token,
                    timeout=self.request_timeout,
                )
            except TypeError:
                self.client = InferenceClient(
                    provider=self.hf_provider,
                    token=token,
                    timeout=self.request_timeout,
                )
        else:
            try:
                self.client = InferenceClient(
                    model=self.model_name,
                    api_key=token,
                    timeout=self.request_timeout,
                )
            except TypeError:
                self.client = InferenceClient(
                    model=self.model_name,
                    token=token,
                    timeout=self.request_timeout,
                )

    def _truncate_prompt(self, prompt: str) -> str:
        encoded = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_input_tokens,
            return_tensors=None,
        )
        return self.tokenizer.decode(encoded["input_ids"], skip_special_tokens=True)

    def _call_one(self, prompt: str, truncate: bool = True) -> Any:
        # truncate=False: caller already applied _truncate_prompt (the HF fast
        # tokenizer is not thread-safe, so concurrent callers pre-truncate on
        # one thread and pass truncate=False).
        if truncate:
            prompt = self._truncate_prompt(prompt)

        if self.backend == "ida":
            def _do_call() -> Any:
                with CostTracker.time_call() as call_timer:
                    response = self.client.completions.create(
                        model=self.model_name,
                        prompt=prompt,
                        temperature=0.0,
                        max_tokens=1,
                        logprobs=self.top_logprobs,
                    )

                if self.cost_tracker is not None:
                    self.cost_tracker.record_completions_api_call(
                        response=response,
                        elapsed_seconds=call_timer.elapsed_seconds,
                        tag=self.cost_tag,
                    )

                return response

            # Retries on transient IDA errors (model cold-start, rate limits,
            # connection hiccups) instead of letting one 503 kill the whole
            # reranking run -- this crashed the apps/e5-base rerank job twice
            # on 2026-08-27 before this fix. See src/utils/retry.py.
            return call_with_retry(_do_call, call_tag="rerank_pointwise")

        if self.backend == "local_hf":
            return self._call_one_local_hf(prompt)

        if self.backend == "hf_text":
            # This is non-chat/plain generation. It only works for HF models/providers
            # that support task=text-generation.
            return self.client.text_generation(
                prompt,
                model=self.model_name,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0,
                return_full_text=False,
            )

        if self.backend == "hf_chat":
            # Technical chat API call, but the prompt itself remains your exact reranker prompt.
            messages = [{"role": "user", "content": prompt}]
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_new_tokens,
                    temperature=0.0,
                )
                return str(response.choices[0].message.content or "")
            except AttributeError:
                response = self.client.chat_completion(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_new_tokens,
                    temperature=0.0,
                )
                return str(response.choices[0].message.content or "")

        raise ValueError(f"Unknown backend: {self.backend}")

    @staticmethod
    def _logsumexp(values: List[float]) -> float:
        if not values:
            raise ValueError("Cannot compute logsumexp over an empty list.")
        max_value = max(values)
        return max_value + math.log(sum(math.exp(value - max_value) for value in values))

    def _score_from_ida_response(self, response: Any) -> float:
        choice = response.choices[0]

        if choice.logprobs is None:
            raise RuntimeError(f"No logprobs returned by IDA API. Choice text: {repr(choice.text)}")
        if not choice.logprobs.top_logprobs:
            raise RuntimeError(f"No top_logprobs returned by IDA API. Choice text: {repr(choice.text)}")

        top_logprobs: Dict[str, float] = choice.logprobs.top_logprobs[0]
        yes_logprobs: List[float] = []
        no_logprobs: List[float] = []

        for token, logprob in top_logprobs.items():
            normalized = str(token).strip().lower()
            if normalized == "yes":
                yes_logprobs.append(float(logprob))
            elif normalized == "no":
                no_logprobs.append(float(logprob))

        if not yes_logprobs or not no_logprobs:
            raise RuntimeError(
                f"Missing Yes/No logprobs.\n"
                f"Generated text: {repr(choice.text)}\n"
                f"Top logprobs: {top_logprobs}"
            )

        yes_logit = self._logsumexp(yes_logprobs)
        no_logit = self._logsumexp(no_logprobs)
        yes_prob = math.exp(yes_logit)
        no_prob = math.exp(no_logit)
        return float(yes_prob / (yes_prob + no_prob))

    @staticmethod
    def _score_from_generated_text(generated_text: str) -> float:
        text = (generated_text or "").strip().lower()

        match = re.search(r"\b(yes|no)\b", text)
        if match:
            return 1.0 if match.group(1) == "yes" else 0.0

        compact = re.sub(r"[^a-z]", "", text)
        if compact.startswith("yes"):
            return 1.0
        if compact.startswith("no"):
            return 0.0

        # Unknown answer: neutral score. Stable sorting in the reranker preserves first-stage order for ties.
        return 0.5


    def _decode_new_tokens(self, input_ids, output_ids) -> str:
        generated_ids = output_ids[input_ids.shape[-1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def _call_one_local_hf(self, prompt: str) -> str:
        """Single local generation call. score_yes_batch uses true batching for local_hf."""
        import torch

        prompt = self._truncate_prompt(prompt)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        return self._decode_new_tokens(inputs["input_ids"][0], outputs[0])

    def _score_yes_batch_local_hf(self, prompts: List[str], batch_size: int) -> List[float]:
        """True batched local generation for Hugging Face transformers."""
        if not prompts:
            return []

        import torch

        scores: List[float] = []
        batch_size = max(int(batch_size), 1)

        for start in range(0, len(prompts), batch_size):
            batch_prompts = [self._truncate_prompt(p) for p in prompts[start:start + batch_size]]
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input_tokens,
            ).to(self.device)

            input_lengths = inputs["attention_mask"].sum(dim=1).tolist()

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            for row_idx, output_ids in enumerate(outputs):
                # With left padding, new tokens start after the padded input sequence length.
                # This is safer than using input_lengths when tokenizer.padding_side changes.
                generated_ids = output_ids[inputs["input_ids"].shape[1]:]
                generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                scores.append(self._score_from_generated_text(generated_text))

        return scores

    def score_one(self, prompt: str, truncate: bool = True) -> float:
        output = self._call_one(prompt, truncate=truncate)
        if self.backend == "ida":
            return self._score_from_ida_response(output)
        return self._score_from_generated_text(str(output))

    def score_yes_batch(self, prompts: List[str], batch_size: int) -> List[float]:
        if self.backend == "local_hf":
            return self._score_yes_batch_local_hf(prompts, batch_size)

        if not prompts:
            return []

        scores: List[float] = [0.0] * len(prompts)

        def run_one(idx: int, prompt: str) -> None:
            scores[idx] = self.score_one(prompt)

        max_workers = min(max(int(batch_size), 1), len(prompts))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_one, idx, prompt) for idx, prompt in enumerate(prompts)]
            for future in as_completed(futures):
                future.result()

        return scores

