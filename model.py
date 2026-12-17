"""Model loading and local inference module for MedAnswer AI.

Loads the Qwen/Qwen2.5-0.5B-Instruct base model and the trained GRPO LoRA
adapter from hacene0602/pubmedqa-grpo using Hugging Face Transformers and PEFT.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

BASE_MODEL_ID = os.getenv("MEDANSWER_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_REPO_ID = os.getenv("MEDANSWER_ADAPTER_REPO", "hacene0602/pubmedqa-grpo")
HF_TOKEN = os.getenv("HF_TOKEN") or None

ValidLabel = Literal["yes", "no", "maybe"]

SYSTEM_PROMPT = (
    "You are a biomedical research question-answering assistant. "
    "Given a biomedical research context and a research question, "
    "predict exactly one final decision label: yes, no, or maybe. "
    "Respond with only one word: yes, no, or maybe."
)

_LABEL_PATTERN = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


class ModelLoadError(RuntimeError):
    """Raised when the tokenizer, base model, or LoRA adapter fails to load."""


class InferenceError(RuntimeError):
    """Raised when local inference fails or returns an unparseable prediction."""


@dataclass(frozen=True)
class LoadedMedAnswerModel:
    """Container holding the cached model, tokenizer, and runtime metadata."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: str
    dtype: str
    base_model_id: str
    adapter_repo_id: str
    lora_r: int | None
    lora_alpha: int | None
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned by local MedAnswer AI inference."""

    label: ValidLabel
    raw_output: str
    processing_time_sec: float
    device: str
    dtype: str
    base_model_id: str
    adapter_repo_id: str


def resolve_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    """Select memory-efficient dtype: bf16/fp16 on CUDA, bfloat16 on CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return device, dtype
    # Use bfloat16 on CPU to halve model weight RAM (~50% reduction vs float32).
    return torch.device("cpu"), torch.bfloat16


def get_device_summary() -> str:
    """Return a human-readable description of the active execution device."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return f"CUDA ({gpu_name})"
    return "CPU"


def is_model_loaded() -> bool:
    """Return True only if the model is already cached in memory."""
    return load_medanswer_model.cache_info().currsize > 0


def get_loaded_model_info() -> LoadedMedAnswerModel | None:
    """Return the cached model container if already loaded, else None."""
    if not is_model_loaded():
        return None
    return load_medanswer_model()


@lru_cache(maxsize=1)
def load_medanswer_model(
    base_model_id: str = BASE_MODEL_ID,
    adapter_repo_id: str = ADAPTER_REPO_ID,
) -> LoadedMedAnswerModel:
    """Load and cache the tokenizer, base model, and PEFT LoRA adapter.

    Steps:
    1. Load tokenizer from the trained adapter repository.
    2. Inspect PEFT adapter configuration.
    3. Load the original base model (Qwen/Qwen2.5-0.5B-Instruct).
    4. Attach the trained LoRA adapter via PeftModel.
    5. Set evaluation mode on the target device (CUDA or CPU).
    """
    device, dtype = resolve_device_and_dtype()
    if device.type == "cpu":
        # Bound CPU thread pools to limit per-thread memory arenas in cloud containers.
        torch.set_num_threads(min(4, os.cpu_count() or 2))
    token_kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}

    try:
        logger.info("Loading tokenizer from %s", adapter_repo_id)
        tokenizer = AutoTokenizer.from_pretrained(adapter_repo_id, **token_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load tokenizer from '{adapter_repo_id}': {exc}"
        ) from exc

    try:
        logger.info("Reading PEFT adapter config from %s", adapter_repo_id)
        peft_config = PeftConfig.from_pretrained(adapter_repo_id, **token_kwargs)
        resolved_base_id = base_model_id or peft_config.base_model_name_or_path
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load PEFT adapter config from '{adapter_repo_id}': {exc}"
        ) from exc

    try:
        logger.info("Loading base model %s (%s, %s)", resolved_base_id, device, dtype)
        base_model = AutoModelForCausalLM.from_pretrained(
            resolved_base_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            **token_kwargs,
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load base model '{resolved_base_id}': {exc}"
        ) from exc

    try:
        logger.info("Applying LoRA adapter %s", adapter_repo_id)
        peft_model = PeftModel.from_pretrained(
            base_model,
            adapter_repo_id,
            is_trainable=False,
            **token_kwargs,
        )
        peft_model.to(device)
        peft_model.eval()
        gc.collect()
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to attach LoRA adapter '{adapter_repo_id}': {exc}"
        ) from exc

    raw_targets = getattr(peft_config, "target_modules", None)
    target_modules = tuple(sorted(raw_targets)) if raw_targets else ()

    return LoadedMedAnswerModel(
        model=peft_model,
        tokenizer=tokenizer,
        device=get_device_summary(),
        dtype=str(dtype).replace("torch.", ""),
        base_model_id=resolved_base_id,
        adapter_repo_id=adapter_repo_id,
        lora_r=getattr(peft_config, "r", None),
        lora_alpha=getattr(peft_config, "lora_alpha", None),
        target_modules=target_modules,
    )


def build_prompt(
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    question: str,
) -> str:
    """Format the PubMedQA context and question using the model chat template."""
    user_content = (
        f"Context:\n{context.strip()}\n\n"
        f"Question:\n{question.strip()}\n\n"
        "Answer with exactly one label: yes, no, or maybe."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def extract_label(generated_text: str) -> ValidLabel:
    """Extract exactly one valid PubMedQA label (yes, no, or maybe)."""
    cleaned = generated_text.strip()
    if not cleaned:
        raise InferenceError("Model returned an empty response.")

    matches = _LABEL_PATTERN.findall(cleaned)
    if not matches:
        raise InferenceError(
            f"Model output did not contain a valid label (yes, no, or maybe). "
            f"Raw output: {cleaned!r}"
        )

    # Prefer the first clear label token produced by the model.
    label = matches[0].lower()
    if label not in ("yes", "no", "maybe"):
        raise InferenceError(f"Unexpected extracted label: {label!r}")
    return label  # type: ignore[return-value]


def predict_pubmedqa(
    context: str,
    question: str,
    max_new_tokens: int = 8,
    max_input_tokens: int = 1024,
    loaded_model: LoadedMedAnswerModel | None = None,
) -> PredictionResult:
    """Run local inference with the cached GRPO LoRA model and return a prediction."""
    if not context or not context.strip():
        raise ValueError("Biomedical context must not be empty.")
    if not question or not question.strip():
        raise ValueError("Research question must not be empty.")

    loaded = loaded_model if loaded_model is not None else load_medanswer_model()
    prompt = build_prompt(loaded.tokenizer, context=context, question=question)

    device = next(loaded.model.parameters()).device
    start_time = time.perf_counter()
    inputs = None
    output_ids = None
    generated_tokens = None

    try:
        inputs = loaded.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_length = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output_ids = loaded.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=loaded.tokenizer.pad_token_id,
                eos_token_id=loaded.tokenizer.eos_token_id,
            )

        generated_tokens = output_ids[0][input_length:]
        raw_output = loaded.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()
    except Exception as exc:
        if isinstance(exc, InferenceError):
            raise
        raise InferenceError(f"Local inference failed: {exc}") from exc
    finally:
        del inputs, output_ids, generated_tokens
        gc.collect()

    elapsed = time.perf_counter() - start_time
    label = extract_label(raw_output)

    return PredictionResult(
        label=label,
        raw_output=raw_output,
        processing_time_sec=elapsed,
        device=loaded.device,
        dtype=loaded.dtype,
        base_model_id=loaded.base_model_id,
        adapter_repo_id=loaded.adapter_repo_id,
    )
