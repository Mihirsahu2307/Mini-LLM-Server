import pytest
import torch

from app.core.llm import LLMEngine
from app.optimizations.prompt_lookup import PromptLookupDecoder, find_draft
from app.optimizations.speculative import accept_or_resample
from tests.test_speculative import target_greedy


def test_find_draft_uses_most_recent_match_of_longest_ngram():
    #                   0  1  2  3  4  5  6  7  8  9 10
    seq = torch.tensor([1, 2, 3, 9, 1, 2, 3, 4, 5, 2, 3])
    # The trailing 3-gram (9 2 3) never appears earlier; the 2-gram (2 3) does,
    # most recently at positions 5-6, followed by 4 5 2 3.
    assert find_draft(seq, max_ngram=3, num_tokens=3).tolist() == [4, 5, 2]
    assert find_draft(seq, max_ngram=3, num_tokens=10).tolist() == [4, 5, 2, 3]


def test_find_draft_prefers_longer_ngrams():
    # The trailing 3-gram (1 2 3) appeared at positions 4-6, followed by 7 9.
    # The shorter 2-gram (2 3) appeared more recently, followed by 8, but the
    # longer match wins.
    seq = torch.tensor([5, 2, 3, 6, 1, 2, 3, 7, 9, 2, 3, 8, 1, 2, 3])
    assert find_draft(seq, max_ngram=3, num_tokens=2).tolist() == [7, 9]


def test_find_draft_ignores_single_token_matches_by_default():
    seq = torch.tensor([4, 7, 8, 9, 5, 4])
    assert find_draft(seq, max_ngram=3, num_tokens=3).numel() == 0
    assert find_draft(seq, max_ngram=3, num_tokens=3, min_ngram=1).tolist() == [7, 8, 9]


def test_find_draft_without_match_is_empty():
    assert find_draft(torch.tensor([1, 2, 3, 4]), max_ngram=3, num_tokens=5).numel() == 0
    assert find_draft(torch.tensor([1]), max_ngram=3, num_tokens=5).numel() == 0
    assert find_draft(torch.tensor([1, 2, 1, 2]), max_ngram=3, num_tokens=0).numel() == 0


@pytest.mark.parametrize("use_kv_cache", [True, False])
@pytest.mark.parametrize("min_ngram,max_ngram,num_tokens", [(1, 1, 1), (2, 3, 5), (1, 2, 10)])
def test_greedy_output_matches_target_model(target_model, prompt, use_kv_cache, min_ngram, max_ngram, num_tokens):
    decoder = PromptLookupDecoder(target_model, max_ngram, num_tokens, min_ngram)
    result = decoder.generate(prompt, max_new_tokens=40, temperature=0, use_kv_cache=use_kv_cache)
    assert torch.equal(result.token_ids, target_greedy(target_model, prompt, 40))


def test_repetitive_text_gets_accepted_guesses(target_model, prompt):
    # The tiny test model falls into a loop under greedy decoding, so the
    # continuation repeats itself and lookups start to hit.
    decoder = PromptLookupDecoder(target_model, max_ngram=3, num_draft_tokens=10)
    result = decoder.generate(prompt, max_new_tokens=60, temperature=0)
    assert result.accepted > 0
    assert result.accepted <= result.drafted


@pytest.mark.parametrize("max_new_tokens", [1, 2, 11, 12, 30])
def test_generates_exactly_max_new_tokens(target_model, prompt, max_new_tokens):
    decoder = PromptLookupDecoder(target_model, max_ngram=3, num_draft_tokens=10)
    generator = torch.Generator().manual_seed(0)
    result = decoder.generate(prompt, max_new_tokens=max_new_tokens, temperature=1.0, generator=generator)
    assert len(result.token_ids) == max_new_tokens


def test_kv_cache_does_not_change_sampled_output(target_model, prompt):
    decoder = PromptLookupDecoder(target_model, max_ngram=3, num_draft_tokens=10)
    outputs = []
    for use_kv_cache in (True, False):
        generator = torch.Generator().manual_seed(42)
        result = decoder.generate(
            prompt, max_new_tokens=40, temperature=1.0, use_kv_cache=use_kv_cache, generator=generator
        )
        outputs.append(result.token_ids)
    assert torch.equal(outputs[0], outputs[1])


def test_stops_after_eos(target_model, prompt):
    expected = target_greedy(target_model, prompt, 20)
    eos = expected[7].item()
    stop = (expected == eos).nonzero()[0].item()
    decoder = PromptLookupDecoder(target_model, max_ngram=3, num_draft_tokens=10)
    result = decoder.generate(prompt, max_new_tokens=20, temperature=0, eos_token_id=eos)
    assert torch.equal(result.token_ids, expected[: stop + 1])


def test_acceptance_rule_with_certain_guess_samples_from_target():
    # A prompt lookup guess is certain, so q is one-hot on the guessed token.
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
    guess = torch.tensor([2])
    q = torch.nn.functional.one_hot(guess, 4).float()
    generator = torch.Generator().manual_seed(0)
    trials = 20000
    counts = torch.zeros(4)
    for _ in range(trials):
        num_accepted, next_token = accept_or_resample(p, q, guess, generator)
        counts[guess[0] if num_accepted == 1 else next_token] += 1
    assert torch.allclose(counts / trials, p[0], atol=0.015)


def test_engine_rejects_both_guessing_modes(target_model, draft_model):
    engine = LLMEngine(
        tokenizer=None,
        target_model=target_model,
        draft_model=draft_model,
        num_draft_tokens=4,
        target_name="target",
        draft_name="draft",
    )
    with pytest.raises(ValueError, match="can't be combined"):
        engine.generate("Hi", use_speculative=True, use_prompt_lookup=True)
