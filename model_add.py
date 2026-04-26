# model_add.py

from haystack.nodes.prompt.invocation_layer import PromptModelInvocationLayer
from llama_cpp import Llama
import logging

logger = logging.getLogger(__name__)

class LlamaCPPInvocationLayer(PromptModelInvocationLayer):
    """
    Custom invocation layer to integrate llama.cpp models (.gguf)
    with Haystack's PromptModel API.
    """

    def __init__(self, model_name_or_path: str, max_length: int = 512, use_gpu: bool = False, **kwargs):
        super().__init__(model_name_or_path=model_name_or_path)
        self.model_name_or_path = model_name_or_path
        self.max_length = max_length
        self.use_gpu = use_gpu

        logger.info(f"Loading Llama model from: {model_name_or_path}")
        self.model = Llama(
            model_path=model_name_or_path,
            n_ctx=max_length,
            n_threads=8,           # Adjust for your CPU
            n_gpu_layers=20 if use_gpu else 0,
            **kwargs
        )

    def invoke(self, prompt: str, **kwargs):
        """
        Generate text from the Llama model.
        """
        logger.info("Running inference on prompt using Llama model...")
        output = self.model(
            prompt,
            max_tokens=self.max_length,
            temperature=0.7,
            top_p=0.9,
            stop=["[INST]", "</s>"]
        )
        return output["choices"][0]["text"]

    def supports(self, model_name_or_path: str) -> bool:
        """Used by Haystack to check compatibility"""
        return model_name_or_path.endswith(".gguf")
