import pytest

from llm_studio.memory import ConversationMemory


def test_memory_keeps_system_prompt_and_respects_max_turns() -> None:
    mem = ConversationMemory(system_prompt="Be concise.", max_turns=2)
    mem.add_user("u1")
    mem.add_assistant("a1")
    mem.add_user("u2")
    mem.add_assistant("a2")
    mem.add_user("u3")
    mem.add_assistant("a3")

    payload = mem.to_payload()
    assert payload[0] == {"role": "system", "content": "Be concise."}
    assert len(payload) == 5
    assert payload[1] == {"role": "user", "content": "u2"}
    assert payload[-1] == {"role": "assistant", "content": "a3"}
    assert mem.turn_count() == 2


def test_memory_rejects_empty_messages_and_invalid_max_turns() -> None:
    with pytest.raises(ValueError, match="max_turns"):
        ConversationMemory(max_turns=0)

    mem = ConversationMemory()
    with pytest.raises(ValueError, match="User message"):
        mem.add_user("   ")
    with pytest.raises(ValueError, match="Assistant message"):
        mem.add_assistant("")


def test_memory_payload_is_isolated_from_external_mutation() -> None:
    mem = ConversationMemory(system_prompt="Sys")
    mem.add_user("hello")

    payload = mem.to_payload()
    payload[1]["content"] = "mutated"

    assert mem.to_payload()[1]["content"] == "hello"