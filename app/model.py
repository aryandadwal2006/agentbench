import os

import torch


class ModelRunner:
    def __init__(self, model=None):
        self.model_name = model or os.getenv("MODEL_NAME", "facebook/opt-125m")
        self.engine = None

    def load(self):
        if self.engine is None:
            from vllm import LLM
            self.engine = LLM(model=self.model_name)
        return self.engine

    def generate(self, prompt, max_tokens=256):
        from vllm import SamplingParams

        engine = self.load()
        outputs = engine.generate(
            [prompt],
            SamplingParams(temperature=0, max_tokens=max_tokens)
        )
        result = outputs[0].outputs[0]
        token_count = len(result.token_ids)
        return result.text.strip(), token_count
