from typing import List, Generator


class NaiveGenerator:
    """A naive, autoregressive generator without KV caching or batching."""

    def __init__(self, model_name: str, device: str = "cpu"):
        # TODO: Load HF model using AutoModelForCausalLM
        # self.device = device
        # self.model = ...
        pass

    def generate(
        self,
        prompt_token_ids: List[int],
        max_new_tokens: int = 50,
        top_k: int = -1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
    ) -> List[int]:
        """
        Generate tokens completely (blocks until finished).

        Algorithm:
        1. Initialize current_tokens with prompt_token_ids
        2. Loop up to max_new_tokens:
           a. Convert current_tokens to tensor
           b. Run forward pass through model
           c. Extract logits for the last token
           d. Sample next_token using sample_top_k_top_p
           e. Append next_token to current_tokens
           f. Break if next_token == eos_token_id
        3. Return the generated tokens (excluding prompt)
        """
        pass

    def generate_stream(
        self,
        prompt_token_ids: List[int],
        max_new_tokens: int = 50,
        top_k: int = -1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
    ) -> Generator[int, None, None]:
        """
        Generate tokens one by one (yields each token as it's generated).
        Same algorithm as `generate()`, but yields the newly sampled token
        at each step instead of accumulating them.
        """
        pass
