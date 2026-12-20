import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

VOCAB_SIZE = 64


def tiny_gpt2(seed: int, n_layer: int) -> GPT2LMHeadModel:
    """A small randomly initialised GPT-2, so tests need no downloads."""
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=VOCAB_SIZE, n_positions=128, n_embd=32, n_layer=n_layer, n_head=2)
    return GPT2LMHeadModel(config).eval()


@pytest.fixture(scope="session")
def target_model():
    return tiny_gpt2(seed=0, n_layer=3)


@pytest.fixture(scope="session")
def draft_model():
    return tiny_gpt2(seed=1, n_layer=1)


@pytest.fixture
def prompt():
    return torch.tensor([5, 17, 3, 42, 8])
