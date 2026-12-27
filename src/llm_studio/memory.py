"""Sliding-window conversation memory management."""

from collections import deque
from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    system_prompt: str | None = None
    max_turns: int = 12
    _messages: deque[dict[str, str]] = field(init=False)

    def __post_init__(self) -> None:
        if self.max_turns < 1:
            raise ValueError("max_turns must be at least 1.")
        self._messages = deque(maxlen=self.max_turns * 2)

    def add_user(self, content: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("User message cannot be empty.")
        self._messages.append({"role": "user", "content": cleaned})

    def add_assistant(self, content: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Assistant message cannot be empty.")
        self._messages.append({"role": "assistant", "content": cleaned})

    def set_system_prompt(self, prompt: str | None) -> None:
        self.system_prompt = prompt.strip() if prompt else None

    def clear(self) -> None:
        self._messages.clear()

    def turn_count(self) -> int:
        return len(self._messages) // 2

    def to_payload(self) -> list[dict[str, str]]:
        payload: list[dict[str, str]] = []
        if self.system_prompt:
            payload.append({"role": "system", "content": self.system_prompt})
        payload.extend(dict(msg) for msg in self._messages)
        return payload