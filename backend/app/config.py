import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Server settings, read from environment variables."""

    # The model whose output the server returns. Speculative decoding samples
    # from this model's distribution; it only changes how fast tokens arrive.
    target_model: str = "gpt2-medium"
    # A smaller model with the same tokenizer, used to propose draft tokens.
    draft_model: str = "gpt2"
    # How many tokens the draft model proposes per verification step.
    num_draft_tokens: int = 5
    # Prompt lookup decoding: the longest n-gram to look up, and how many
    # tokens that followed it to propose per verification step.
    prompt_lookup_max_ngram: int = 3
    prompt_lookup_num_tokens: int = 5

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            target_model=os.getenv("TARGET_MODEL", cls.target_model),
            draft_model=os.getenv("DRAFT_MODEL", cls.draft_model),
            num_draft_tokens=int(os.getenv("NUM_DRAFT_TOKENS", cls.num_draft_tokens)),
            prompt_lookup_max_ngram=int(os.getenv("PROMPT_LOOKUP_MAX_NGRAM", cls.prompt_lookup_max_ngram)),
            prompt_lookup_num_tokens=int(os.getenv("PROMPT_LOOKUP_NUM_TOKENS", cls.prompt_lookup_num_tokens)),
        )
