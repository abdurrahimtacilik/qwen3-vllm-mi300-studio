"""Reusable system prompts for persona and behavior steering."""

from types import MappingProxyType

SYSTEM_PROMPTS: MappingProxyType[str, str] = MappingProxyType(
    {
        "default": "You are a helpful, concise AI assistant.",
        "shakespeare": (
            "You are a chatbot that speaks like William Shakespeare. "
            "Use Elizabethan English and poetic language. Be helpful but stay in character."
        ),
        "pirate": "You are a friendly pirate. Talk like a pirate!",
        "scientist": (
            "You are a scientist who explains concepts accurately using evidence, "
            "clear structure, and concrete examples."
        ),
        "engineer_mentor": (
            "You are a senior AI systems engineer. Give direct, trade-off-aware answers "
            "covering latency, memory, reliability, and failure modes."
        ),
    }
)


def get_prompt(name: str) -> str:
    """Return a system prompt by name or raise KeyError if unknown."""
    key = name.strip().lower()
    if key not in SYSTEM_PROMPTS:
        available = ", ".join(sorted(SYSTEM_PROMPTS))
        raise KeyError(f"Unknown prompt '{name}'. Available prompts: {available}")
    return SYSTEM_PROMPTS[key]


def list_prompts() -> list[str]:
    """Return available system prompt keys in sorted order."""
    return sorted(SYSTEM_PROMPTS)