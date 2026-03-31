from typing import List, Optional


class TokenizerWrapper:
    """Wrapper around HuggingFace tokenizer."""

    def __init__(self, model_name: str):
        # TODO: Load HF tokenizer
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        pass

    def encode(self, text: str) -> List[int]:
        """Convert string to a list of token IDs."""
        pass

    def decode(self, token_ids: List[int]) -> str:
        """Convert a list of token IDs back to a string."""
        pass

    @property
    def eos_token_id(self) -> int:
        pass
