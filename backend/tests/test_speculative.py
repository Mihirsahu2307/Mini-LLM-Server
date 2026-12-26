import pytest
import torch

from app.optimizations.speculative import SpeculativeDecoder, accept_or_resample, to_probs


def target_greedy(model, prompt, max_new_tokens, use_cache=True):
    with torch.no_grad():
        out = model.generate(
            input_ids=prompt.unsqueeze(0),
            attention_mask=torch.ones_like(prompt).unsqueeze(0),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
            pad_token_id=0,
        )
    return out[0, len(prompt):]


@pytest.mark.parametrize("use_kv_cache", [True, False])
@pytest.mark.parametrize("num_draft_tokens", [1, 3, 5])
def test_greedy_output_matches_target_model(target_model, draft_model, prompt, use_kv_cache, num_draft_tokens):
    decoder = SpeculativeDecoder(target_model, draft_model, num_draft_tokens)
    result = decoder.generate(prompt, max_new_tokens=30, temperature=0, use_kv_cache=use_kv_cache)
    assert torch.equal(result.token_ids, target_greedy(target_model, prompt, 30))


def test_draft_model_identical_to_target_accepts_everything(target_model, prompt):
    decoder = SpeculativeDecoder(target_model, target_model, num_draft_tokens=4)
    result = decoder.generate(prompt, max_new_tokens=20, temperature=0)
    assert result.accepted == result.drafted > 0


@pytest.mark.parametrize("max_new_tokens", [1, 2, 6, 7, 13])
def test_generates_exactly_max_new_tokens(target_model, draft_model, prompt, max_new_tokens):
    decoder = SpeculativeDecoder(target_model, draft_model, num_draft_tokens=5)
    generator = torch.Generator().manual_seed(0)
    result = decoder.generate(prompt, max_new_tokens=max_new_tokens, temperature=1.0, generator=generator)
    assert len(result.token_ids) == max_new_tokens


def test_stops_after_eos(target_model, draft_model, prompt):
    expected = target_greedy(target_model, prompt, 20)
    eos = expected[7].item()
    stop = (expected == eos).nonzero()[0].item()
    decoder = SpeculativeDecoder(target_model, draft_model, num_draft_tokens=3)
    result = decoder.generate(prompt, max_new_tokens=20, temperature=0, eos_token_id=eos)
    assert torch.equal(result.token_ids, expected[: stop + 1])


def test_kv_cache_does_not_change_sampled_output(target_model, draft_model, prompt):
    decoder = SpeculativeDecoder(target_model, draft_model, num_draft_tokens=4)
    outputs = []
    for use_kv_cache in (True, False):
        generator = torch.Generator().manual_seed(1234)
        result = decoder.generate(
            prompt, max_new_tokens=25, temperature=1.0, use_kv_cache=use_kv_cache, generator=generator
        )
        outputs.append(result.token_ids)
    assert torch.equal(outputs[0], outputs[1])


def test_acceptance_rule_samples_from_target_distribution():
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
    q = torch.tensor([[0.4, 0.4, 0.1, 0.1]])
    generator = torch.Generator().manual_seed(0)
    trials = 20000
    counts = torch.zeros(4)
    for _ in range(trials):
        draft = torch.multinomial(q[0], 1, generator=generator)
        num_accepted, next_token = accept_or_resample(p, q, draft, generator)
        first = draft[0] if num_accepted == 1 else next_token
        counts[first] += 1
    assert torch.allclose(counts / trials, p[0], atol=0.015)


def test_greedy_acceptance_rule():
    target_logits = torch.tensor([[0.0, 5.0, 1.0], [3.0, 0.0, 1.0], [0.0, 0.0, 9.0]])
    p = to_probs(target_logits, temperature=0)
    q = to_probs(torch.tensor([[0.0, 5.0, 1.0], [0.0, 4.0, 1.0]]), temperature=0)
    # First draft token matches the target's argmax (1), the second (1) does not (target wants 0).
    num_accepted, next_token = accept_or_resample(p, q, torch.tensor([1, 1]))
    assert num_accepted == 1
    assert next_token.item() == 0
