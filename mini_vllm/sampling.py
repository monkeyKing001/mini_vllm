import torch


def sample_top_k_top_p(
    logits: torch.Tensor, top_k: int = -1, top_p: float = 1.0, temperature: float = 1.0
) -> int:
    """
    Sample next token ID from logits using top-k, top-p, and temperature.

    Args:
        logits: Tensor of shape (vocab_size,)
        top_k: Number of highest probability vocabulary tokens to keep. -1 means no filtering.
        top_p: Cumulative probability of parameter highest probability vocabulary tokens to keep.
        temperature: Controls randomness in generating text.

    Returns:
        Sampled token ID
    """
    # TODO: Implement sampling
    # 1. Apply temperature scaling (divide logits by temperature)
    # 2. Apply top-k filtering (set logits below top-k threshold to -inf)
    # 3. Apply top-p filtering (set logits outside cumulative probability to -inf)
    # 4. Compute softmax probabilities
    # 5. Sample using torch.multinomial
    pass
