import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import Settings
from app.optimizations.prompt_lookup import PromptLookupDecoder
from app.optimizations.speculative import SpeculativeDecoder


@dataclass
class GenerationResult:
    text: str  # the completion only, without the prompt
    tokens_generated: int
    generation_time_ms: int
    speculative_tokens_drafted: int
    speculative_tokens_accepted: int
    kv_cache: bool


class LLMEngine:
    """Generates text from the target model, optionally with speculative decoding
    or prompt lookup decoding.

    Both paths sample from the same distribution (the target model at the given
    temperature, no top-k or top-p), so the optimization switches only change
    speed, not what the model can say.
    """

    def __init__(
        self,
        tokenizer: Any,
        target_model: Any,
        draft_model: Any,
        num_draft_tokens: int,
        target_name: str,
        draft_name: str,
        prompt_lookup_max_ngram: int = 3,
        prompt_lookup_num_tokens: int = 5,
    ):
        if draft_model.config.vocab_size != target_model.config.vocab_size:
            raise ValueError(
                f"Draft model {draft_name} and target model {target_name} must share a vocabulary"
            )
        self.tokenizer = tokenizer
        self.target_model = target_model.eval()
        self.draft_model = draft_model.eval()
        self.target_name = target_name
        self.draft_name = draft_name
        self.device = next(target_model.parameters()).device
        self.context_length = target_model.config.max_position_embeddings
        self.speculative_decoder = SpeculativeDecoder(target_model, draft_model, num_draft_tokens)
        self.prompt_lookup_decoder = PromptLookupDecoder(
            target_model, prompt_lookup_max_ngram, prompt_lookup_num_tokens
        )
        # One generation at a time: the models are shared and requests run in
        # FastAPI's thread pool.
        self._lock = threading.Lock()

    @classmethod
    def load(cls, settings: Settings) -> "LLMEngine":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(
            tokenizer=AutoTokenizer.from_pretrained(settings.target_model),
            target_model=AutoModelForCausalLM.from_pretrained(settings.target_model).to(device),
            draft_model=AutoModelForCausalLM.from_pretrained(settings.draft_model).to(device),
            num_draft_tokens=settings.num_draft_tokens,
            target_name=settings.target_model,
            draft_name=settings.draft_model,
            prompt_lookup_max_ngram=settings.prompt_lookup_max_ngram,
            prompt_lookup_num_tokens=settings.prompt_lookup_num_tokens,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        use_speculative: bool = True,
        use_kv_cache: bool = True,
        use_prompt_lookup: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> GenerationResult:
        if use_speculative and use_prompt_lookup:
            raise ValueError("Turn off use_speculative to use prompt lookup decoding; they can't be combined")
        input_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"][0].to(self.device)
        if len(input_ids) + max_tokens > self.context_length:
            raise ValueError(
                f"Prompt ({len(input_ids)} tokens) plus max_tokens ({max_tokens}) is longer "
                f"than the model's context of {self.context_length} tokens"
            )

        with self._lock:
            start = time.perf_counter()
            drafted = accepted = 0
            if use_speculative or use_prompt_lookup:
                decoder = self.speculative_decoder if use_speculative else self.prompt_lookup_decoder
                result = decoder.generate(
                    input_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    use_kv_cache=use_kv_cache,
                    eos_token_id=self.tokenizer.eos_token_id,
                    generator=generator,
                )
                new_ids = result.token_ids
                drafted, accepted = result.drafted, result.accepted
            else:
                new_ids = self._generate_standard(input_ids, max_tokens, temperature, use_kv_cache)
            elapsed_ms = int((time.perf_counter() - start) * 1000)

        return GenerationResult(
            text=self.tokenizer.decode(new_ids, skip_special_tokens=True),
            tokens_generated=len(new_ids),
            generation_time_ms=elapsed_ms,
            speculative_tokens_drafted=drafted,
            speculative_tokens_accepted=accepted,
            kv_cache=use_kv_cache,
        )

    @torch.no_grad()
    def _generate_standard(
        self, input_ids: torch.Tensor, max_tokens: int, temperature: float, use_kv_cache: bool
    ) -> torch.Tensor:
        if temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
        else:
            sampling = {"do_sample": False}
        outputs = self.target_model.generate(
            input_ids=input_ids.unsqueeze(0),
            attention_mask=torch.ones_like(input_ids).unsqueeze(0),
            max_new_tokens=max_tokens,
            use_cache=use_kv_cache,
            pad_token_id=self.tokenizer.eos_token_id,
            **sampling,
        )
        return outputs[0, len(input_ids):]
