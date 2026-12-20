"""Speculative decoding.

A small draft model proposes a few tokens, the target model scores all of them
in a single forward pass, and a rejection-sampling rule keeps the longest
prefix the target agrees with (Leviathan et al., 2023, arXiv:2211.17192).
The output follows the target model's distribution exactly; the draft model
only changes how many target forward passes are needed.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch

from app.optimizations.kv_cache import crop_cache, forward


@dataclass
class SpeculativeResult:
    token_ids: torch.Tensor  # 1-D tensor of newly generated token ids
    drafted: int  # draft tokens proposed in total
    accepted: int  # draft tokens the target model accepted


def to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Turn logits into the distribution we sample from.

    Temperature 0 means greedy decoding, which is a one-hot distribution on the
    argmax. Using one-hot distributions lets the same acceptance rule handle
    greedy decoding: a draft token is kept exactly when it is the target's
    argmax, and on a mismatch the target's argmax is emitted instead.
    """
    if temperature <= 0:
        one_hot = torch.nn.functional.one_hot(logits.argmax(dim=-1), logits.shape[-1])
        return one_hot.to(torch.float32)
    return torch.softmax(logits.float() / temperature, dim=-1)


def sample(probs: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(0)


def accept_or_resample(
    p: torch.Tensor,
    q: torch.Tensor,
    draft_tokens: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> Tuple[int, torch.Tensor]:
    """Run the speculative sampling acceptance rule.

    Args:
        p: [k + 1, V] target probabilities at each draft position, plus one more
            for the token after the last draft token.
        q: [k, V] draft probabilities the draft tokens were sampled from.
        draft_tokens: [k] the draft tokens.

    Returns:
        How many draft tokens were accepted, and the one extra token to append
        after them (a resample on rejection, or a bonus token from the target
        when every draft token was accepted).
    """
    k = draft_tokens.shape[0]
    for i in range(k):
        token = draft_tokens[i]
        r = torch.rand((), generator=generator, device=p.device)
        # Accept with probability min(1, p/q). Written as r * q < p to avoid a
        # division; q > 0 because the token was sampled from q.
        if r * q[i, token] < p[i, token]:
            continue
        residual = torch.clamp(p[i] - q[i], min=0)
        total = residual.sum()
        return i, sample(residual / total if total > 0 else p[i], generator)
    return k, sample(p[k], generator)


class SpeculativeDecoder:
    def __init__(self, target_model: Any, draft_model: Any, num_draft_tokens: int = 5):
        if num_draft_tokens < 1:
            raise ValueError("num_draft_tokens must be at least 1")
        self.target_model = target_model
        self.draft_model = draft_model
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
        # With the KV cache on, each model keeps keys/values for the first
        # *_len tokens of seq and is only fed the tokens after that.
        target_past = draft_past = None
        target_len = draft_len = 0
        drafted = accepted = 0

        while seq.shape[0] - prompt_len < max_new_tokens:
            remaining = max_new_tokens - (seq.shape[0] - prompt_len)
            # Each step emits up to k + 1 tokens, so never draft past the budget.
            k = min(self.num_draft_tokens, remaining - 1)
            start = seq.shape[0]

            # 1. The draft model proposes k tokens one at a time.
            draft_list: List[torch.Tensor] = []
            q_rows: List[torch.Tensor] = []
            draft_input = seq[draft_len:] if use_kv_cache else seq
            for _ in range(k):
                logits, draft_past = forward(self.draft_model, draft_input, draft_past, use_kv_cache)
                q = to_probs(logits[-1], temperature)
                token = sample(q, generator)
                q_rows.append(q)
                draft_list.append(token)
                if use_kv_cache:
                    draft_input = token.view(1)
                else:
                    draft_input = torch.cat([seq, torch.stack(draft_list)])
            draft_tokens = torch.stack(draft_list) if k else seq.new_empty(0)

            # 2. The target model scores the prompt plus all drafts in one pass.
            candidate = torch.cat([seq, draft_tokens])
            target_input = candidate[target_len:] if use_kv_cache else candidate
            logits, target_past = forward(self.target_model, target_input, target_past, use_kv_cache)
            # The last k + 1 rows predict the k draft tokens and the token after them.
            p = to_probs(logits[-(k + 1):], temperature)
            q = torch.stack(q_rows) if k else p.new_empty(0, p.shape[-1])

            # 3. Keep the agreed prefix and append one token from the target.
            num_accepted, next_token = accept_or_resample(p, q, draft_tokens, generator)
            drafted += k
            accepted += num_accepted
            seq = torch.cat([seq, draft_tokens[:num_accepted], next_token.view(1)])

            # 4. Drop cached keys/values for rejected draft tokens.
            if use_kv_cache:
                target_len = start + num_accepted
                target_past = crop_cache(target_past, target_len)
                if k:
                    draft_len = min(start + k - 1, start + num_accepted)
                    draft_past = crop_cache(draft_past, draft_len)

            if eos_token_id is not None:
                eos_positions = (seq[start:] == eos_token_id).nonzero()
                if len(eos_positions):
                    seq = seq[: start + eos_positions[0].item() + 1]
                    break

        return SpeculativeResult(token_ids=seq[prompt_len:], drafted=drafted, accepted=accepted)
