"""Compare decoding speed with and without the guessing optimizations.

Run from backend/:

    python -m scripts.benchmark_decoding                    # the configured models
    python -m scripts.benchmark_decoding --random-weights

--random-weights builds gpt2-medium and gpt2 shaped models with random
weights, so nothing is downloaded. Their speed per forward pass is the same as
the real models', but their text is meaningless, so how many guesses get
accepted (and so the end-to-end speedup) only means something with real
weights.
"""

import argparse
import statistics
import time

import torch

from app.config import Settings
from app.core.llm import LLMEngine

PROMPTS = {
    "repeat a passage": (
        "The museum opens at nine in the morning and closes at six in the evening. "
        "Tickets cost twelve dollars for adults and six dollars for children. "
        "Guided tours leave from the main hall every hour.\n\n"
        "Here is the notice again, word for word:\n\n"
        "The museum opens at"
    ),
    "edit code": (
        "def mean(values):\n"
        "    total = 0\n"
        "    for value in values:\n"
        "        total += value\n"
        "    return total / len(values)\n\n"
        "# The same function, with a guard for empty lists:\n\n"
        "def mean(values):\n"
    ),
    "open-ended": "Once upon a time, in a small village by the sea, there lived",
}

MODES = {
    "standard": {"use_speculative": False},
    "speculative": {"use_speculative": True},
    "prompt lookup": {"use_speculative": False, "use_prompt_lookup": True},
}


def random_engine(settings: Settings) -> LLMEngine:
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    target = GPT2LMHeadModel(GPT2Config(n_layer=24, n_embd=1024, n_head=16))  # gpt2-medium shape
    draft = GPT2LMHeadModel(GPT2Config())  # gpt2 shape
    try:
        tokenizer = AutoTokenizer.from_pretrained(settings.target_model, local_files_only=True)
    except OSError:
        tokenizer = None
    return LLMEngine(
        tokenizer or ByteTokenizer(),
        target,
        draft,
        settings.num_draft_tokens,
        "random gpt2-medium",
        "random gpt2",
        settings.prompt_lookup_max_ngram,
        settings.prompt_lookup_num_tokens,
    )


class ByteTokenizer:
    """Stands in for the GPT-2 tokenizer when it can't be downloaded."""

    eos_token_id = 50256

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([list(text.encode("utf-8"))])}

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids.tolist() if i < 256).decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random-weights", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    settings = Settings.from_env()
    engine = random_engine(settings) if args.random_weights else LLMEngine.load(settings)
    engine.generate("warm up", max_tokens=8, temperature=args.temperature, use_speculative=False)

    print(f"target: {engine.target_name}, draft: {engine.draft_name}, device: {engine.device}, "
          f"threads: {torch.get_num_threads()}, max_tokens: {args.max_tokens}, "
          f"temperature: {args.temperature}, KV cache on, median of {args.repeats} runs\n")
    print(f"{'prompt':<18} {'mode':<14} {'tokens/s':>9} {'speedup':>8} {'accepted':>12}")
    for name, prompt in PROMPTS.items():
        baseline = None
        for mode, flags in MODES.items():
            rates, results = [], []
            for _ in range(args.repeats):
                r = engine.generate(prompt, max_tokens=args.max_tokens, temperature=args.temperature, **flags)
                rates.append(r.tokens_generated / max(r.generation_time_ms, 1) * 1000)
                results.append(r)
            rate = statistics.median(rates)
            baseline = baseline or rate
            r = results[-1]
            accepted = f"{r.speculative_tokens_accepted}/{r.speculative_tokens_drafted}" if mode != "standard" else "-"
            print(f"{name:<18} {mode:<14} {rate:>9.1f} {rate / baseline:>7.2f}x {accepted:>12}")


if __name__ == "__main__":
    main()
