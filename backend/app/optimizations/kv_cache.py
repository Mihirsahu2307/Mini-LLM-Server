"""KV cache helpers.

Hugging Face causal LMs already keep a key/value cache when called with
use_cache=True. These helpers run a forward pass that reuses it, and trim it
back when tokens it has seen are thrown away (as speculative decoding does
with rejected draft tokens).
"""

from typing import Any, Optional, Tuple

import torch


def forward(
    model: Any, input_ids: torch.Tensor, past: Optional[Any], use_cache: bool
) -> Tuple[torch.Tensor, Optional[Any]]:
    """Run the model on 1-D input_ids that follow the cached tokens.

    Returns the logits for every input position and the updated cache (None
    when use_cache is False).
    """
    out = model(
        input_ids=input_ids.unsqueeze(0),
        past_key_values=past if use_cache else None,
        use_cache=use_cache,
    )
    return out.logits[0], (out.past_key_values if use_cache else None)


def crop_cache(past: Optional[Any], length: int) -> Optional[Any]:
    """Keep only the keys/values for the first `length` tokens."""
    if past is None:
        return None
    if hasattr(past, "crop"):  # transformers Cache objects
        past.crop(length)
        return past
    # Legacy format: one (key, value) pair per layer, each [batch, heads, seq, dim].
    return tuple((key[:, :, :length], value[:, :, :length]) for key, value in past)
