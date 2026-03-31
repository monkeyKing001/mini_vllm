from mini_vllm.tokenizer import TokenizerWrapper


class IncrementalDetokenizer:
    """
    Stateful detokenizer that decodes token streams into incremental text updates.
    Similar to HuggingFace tokenizer's `DecodeStream` or vLLM's implementation.
    """

    def __init__(self, tokenizer: TokenizerWrapper):
        self.tokenizer = tokenizer
        # TODO: Initialize internal state to keep track of accumulated tokens
        # and previously returned text.
        pass

    def step(self, token_id: int) -> str:
        """
        Takes a single new token ID, updates state, and returns the *newly added*
        string delta (if any) since the last step.

        Note: You must handle UTF-8 boundaries. Some tokens represent incomplete
        UTF-8 bytes (like ''), so you cannot just `decode([token_id])`. You must
        decode the accumulated token history and diff it with the previously
        returned string.
        """
        pass

    def get_full_text(self) -> str:
        """Return the complete accumulated text."""
        pass

    def reset(self):
        """Clear the internal state for a new sequence."""
        pass
