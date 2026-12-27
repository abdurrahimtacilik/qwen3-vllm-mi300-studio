"""vLLM inference engine wrapper."""

from dataclasses import dataclass
import time
from typing import Any

from llm_studio.config import ModelConfig, SamplingConfig


@dataclass(frozen=True)
class GenerationResult:
    text: str
    latency_s: float
    model_name: str


class VLLMEngine:
    """Thin, testable wrapper around vLLM's offline LLM engine."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._llm: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        if self._llm is not None:
            return

        try:
            from vllm import LLM  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is not installed in this environment. Install it on a supported GPU/ROCm setup."
            ) from exc

        kwargs: dict[str, Any] = {
            "model": self.config.model_name,
            "dtype": self.config.dtype,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
        }
        if self.config.max_model_len is not None:
            kwargs["max_model_len"] = self.config.max_model_len

        self._llm = LLM(**kwargs)

    def chat(
        self,
        messages: list[dict[str, str]],
        sampling: SamplingConfig | None = None,
    ) -> GenerationResult:
        if not messages:
            raise ValueError("messages cannot be empty.")
        if self._llm is None:
            raise RuntimeError("Engine is not loaded. Call load() before chat().")

        try:
            from vllm import SamplingParams  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("vLLM SamplingParams could not be imported.") from exc

        cfg = sampling or SamplingConfig()
        params = SamplingParams(
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            top_p=cfg.top_p,
        )

        start = time.perf_counter()
        outputs = self._llm.chat(messages, params)
        elapsed = time.perf_counter() - start

        text = outputs[0].outputs[0].text
        return GenerationResult(
            text=text,
            latency_s=elapsed,
            model_name=self.config.model_name,
        )