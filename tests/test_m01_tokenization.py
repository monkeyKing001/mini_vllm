import pytest
import torch
from mini_vllm.tokenizer import TokenizerWrapper
from mini_vllm.sampling import sample_top_k_top_p
from mini_vllm.engine.naive_generator import NaiveGenerator
from mini_vllm.engine.detokenizer import IncrementalDetokenizer

MODEL_NAME = "gpt2"


@pytest.fixture(scope="module")
def tokenizer():
    return TokenizerWrapper(MODEL_NAME)


@pytest.fixture(scope="module")
def generator():
    # Use CPU for tests to ensure they run anywhere
    return NaiveGenerator(MODEL_NAME, device="cpu")


def test_tokenizer_encode_decode(tokenizer):
    text = "Hello, world!"
    token_ids = tokenizer.encode(text)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert all(isinstance(t, int) for t in token_ids)

    decoded_text = tokenizer.decode(token_ids)
    assert decoded_text == text


def test_sample_top_k_top_p():
    # Create fake logits for vocab size 10
    logits = torch.tensor([-10.0, -10.0, 10.0, -10.0, -10.0, 5.0, -10.0, -10.0, -10.0, -10.0])

    # With greedy (top_k=1), it should always pick index 2
    for _ in range(10):
        token_id = sample_top_k_top_p(logits, top_k=1)
        assert token_id == 2

    # With top_k=2, it should pick either 2 or 5
    sampled_tokens = set()
    for _ in range(50):
        token_id = sample_top_k_top_p(logits, top_k=2, temperature=1.0)
        sampled_tokens.add(token_id)
    assert sampled_tokens.issubset({2, 5})


def test_incremental_detokenizer(tokenizer):
    detok = IncrementalDetokenizer(tokenizer)

    # We'll simulate receiving tokens one by one
    # For GPT-2: "Hello" -> [15496], ", " -> [11], "world" -> [318], "!" -> [0]
    token_ids = tokenizer.encode("Hello, world!")

    output_chunks = []
    for token_id in token_ids:
        chunk = detok.step(token_id)
        output_chunks.append(chunk)

    final_string = "".join(output_chunks)
    assert final_string == "Hello, world!"
    assert detok.get_full_text() == "Hello, world!"

    detok.reset()
    assert detok.get_full_text() == ""


def test_naive_generator_e2e(tokenizer, generator):
    prompt = "The quick brown fox"
    prompt_ids = tokenizer.encode(prompt)

    # Use greedy decoding for determinism in test
    generated_ids = generator.generate(
        prompt_token_ids=prompt_ids, max_new_tokens=5, top_k=1, eos_token_id=tokenizer.eos_token_id
    )

    assert isinstance(generated_ids, list)
    assert 0 < len(generated_ids) <= 5

    # Verify it generated *something* new
    generated_text = tokenizer.decode(generated_ids)
    assert len(generated_text) > 0


def test_naive_generator_stream(tokenizer, generator):
    prompt = "Once upon a time"
    prompt_ids = tokenizer.encode(prompt)

    stream = generator.generate_stream(
        prompt_token_ids=prompt_ids, max_new_tokens=3, top_k=1, eos_token_id=tokenizer.eos_token_id
    )

    # It should yield exactly max_new_tokens (unless it hits eos)
    tokens = list(stream)
    assert 0 < len(tokens) <= 3
    assert all(isinstance(t, int) for t in tokens)
