"""Configuration dataclasses for Qwen3 vLLM Inference Studio."""

from dataclasses import dataclass
import os


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


@dataclass(frozen=True)
class ModelConfig:
    model_name: str = "Qwen/Qwen3-4B-Instruct-2507"
    dtype: str = "bfloat16"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int | None = None

    @classmethod
    def from_env(cls) -> "ModelConfig":
        max_len_raw = os.getenv("MAX_MODEL_LEN")
        return cls(
            model_name=os.getenv("MODEL_NAME", cls.model_name),
            dtype=os.getenv("MODEL_DTYPE", cls.dtype),
            tensor_parallel_size=_get_env_int("TENSOR_PARALLEL_SIZE", cls.tensor_parallel_size),
            gpu_memory_utilization=_get_env_float(
                "GPU_MEMORY_UTILIZATION", cls.gpu_memory_utilization
            ),
            max_model_len=int(max_len_raw) if max_len_raw else None,
        )


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.7
    max_tokens: int = 200
    top_p: float = 0.9

    @classmethod
    def from_env(cls) -> "SamplingConfig":
        return cls(
            temperature=_get_env_float("TEMPERATURE", cls.temperature),
            max_tokens=_get_env_int("MAX_TOKENS", cls.max_tokens),
            top_p=_get_env_float("TOP_P", cls.top_p),
        )