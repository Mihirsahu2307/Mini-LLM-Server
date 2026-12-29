"""Prompt lookup decoding.

Speculative decoding with the draft model replaced by a string search: the
last few tokens are looked up earlier in the text, and the tokens that
followed them there become the guesses. The target model checks the guesses
in one forward pass with the same acceptance rule as speculative decoding, so
the output still follows the target model's distribution exactly.

It pays off when the answer repeats parts of the prompt, as in summaries,
quotes, code edits and questions about a given passage, and needs no second
model. The idea is from Yang et al., 2023, "Inference with Reference: Lossless
Acceleration of Large Language Models" (arXiv:2304.04487), and was popularised
as "prompt lookup decoding" by Apoorv Saxena.
"""

from typing import Any, Optional

import torch

from app.optimizations.kv_cache import crop_cache, forward
from app.optimizations.speculative import SpeculativeResult, accept_or_resample, to_probs


def find_draft(seq: torch.Tensor, max_ngram: int, num_tokens: int, min_ngram: int = 2) -> torch.Tensor:
    """Guess the next tokens by finding the text's last n-gram earlier in the text.

    Tries the longest n-gram first, down to min_ngram tokens, and uses the most
    recent earlier match. Returns up to num_tokens tokens that followed it, or
    an empty tensor when nothing matches.

    min_ngram defaults to 2 because a single repeated token (a "the" or a
    comma) is a weak hint, and on a CPU a forward pass that checks guesses
    costs noticeably more than a one-token pass, so bad guesses slow it down.
    """
    length = seq.shape[0]
    if num_tokens < 1:
        return seq.new_empty(0)
    for n in range(min(max_ngram, length - 1), max(min_ngram, 1) - 1, -1):
        tail = seq[-n:]
        # Every earlier n-gram that is followed by at least one token.
        windows = seq[:-1].unfold(0, n, 1)
        matches = (windows == tail).all(dim=1).nonzero().flatten()
        if len(matches):
            start = matches[-1].item() + n
            return seq[start : start + num_tokens]
    return seq.new_empty(0)


class PromptLookupDecoder:
    def __init__(self, target_model: Any, max_ngram: int = 3, num_draft_tokens: int = 5, min_ngram: int = 2):
        if not 1 <= min_ngram <= max_ngram or num_draft_tokens < 1:
            raise ValueError("Need 1 <= min_ngram <= max_ngram and num_draft_tokens >= 1")
        self.target_model = target_model
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.num_draft_tokens = num_draft_tokens

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        use_kv_cache: bool = True,
        eos_token_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> SpeculativeResult:
        """Generate up to max_new_tokens tokens after the 1-D prompt input_ids."""
        seq = input_ids
        prompt_len = seq.shape[0]
        past = None
        cached_len = 0  # tokens of seq whose keys/values are in `past`
        drafted = accepted = 0

        while seq.shape[0] - prompt_len < max_new_tokens:
            remaining = max_new_tokens - (seq.shape[0] - prompt_len)
            # Each step emits up to k + 1 tokens, so never guess past the budget.
            draft_tokens = find_draft(
                seq, self.max_ngram, min(self.num_draft_tokens, remaining - 1), self.min_ngram
            )
            k = draft_tokens.shape[0]
            start = seq.shape[0]

            candidate = torch.cat([seq, draft_tokens])
            target_input = candidate[cached_len:] if use_kv_cache else candidate
            logits, past = forward(self.target_model, target_input, past, use_kv_cache)
            p = to_probs(logits[-(k + 1):], temperature)
            # The guesses are certain, so their "draft distribution" is one-hot.
            # The acceptance rule then keeps guess i with probability p(guess i).
            q = torch.nn.functional.one_hot(draft_tokens, p.shape[-1]).to(p.dtype)

            num_accepted, next_token = accept_or_resample(p, q, draft_tokens, generator)
            drafted += k
            accepted += num_accepted
            seq = torch.cat([seq, draft_tokens[:num_accepted], next_token.view(1)])

            if use_kv_cache:
                cached_len = start + num_accepted
                past = crop_cache(past, cached_len)

            if eos_token_id is not None:
                eos_positions = (seq[start:] == eos_token_id).nonzero()
                if len(eos_positions):
                    seq = seq[: start + eos_positions[0].item() + 1]
                    break

        return SpeculativeResult(token_ids=seq[prompt_len:], drafted=drafted, accepted=accepted)
