import pytest

from llm_studio.config import ModelConfig, SamplingConfig
from llm_studio.engine import VLLMEngine
from llm_studio.prompts import get_prompt, list_prompts


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_NAME", "Qwen/Qwen3-4B-Instruct-2507")
    monkeypatch.setenv("GPU_MEMORY_UTILIZATION", "0.85")
    monkeypatch.setenv("TEMPERATURE", "0.3")
    monkeypatch.setenv("MAX_TOKENS", "120")

    model_cfg = ModelConfig.from_env()
    sampling_cfg = SamplingConfig.from_env()

    assert model_cfg.gpu_memory_utilization == 0.85
    assert sampling_cfg.temperature == 0.3
    assert sampling_cfg.max_tokens == 120


def test_prompts_lookup_and_validation() -> None:
    names = list_prompts()
    assert "engineer_mentor" in names
    assert "Be concise" not in get_prompt("default")
    assert len(get_prompt("default")) > 0

    with pytest.raises(KeyError):
        get_prompt("nonexistent_persona")


def test_engine_guards_before_load() -> None:
    engine = VLLMEngine()
    assert engine.is_loaded is False

    with pytest.raises(ValueError, match="messages cannot be empty"):
        engine.chat([])

    with pytest.raises(RuntimeError, match="not loaded"):
        engine.chat([{"role": "user", "content": "hi"}])