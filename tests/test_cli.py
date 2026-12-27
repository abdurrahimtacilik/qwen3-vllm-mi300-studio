import io
import pytest

from llm_studio.cli import main


def test_cli_dry_run_reset_and_exit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = iter(["hello", "/reset", "after reset", "exit"])
    monkeypatch.setattr("builtins.input", lambda _="": next(inputs))

    exit_code = main(["--dry-run", "--prompt", "engineer_mentor", "--max-turns", "3"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Model:" in captured.out
    assert "[dry-run] payload messages=2, turns=0" in captured.out
    assert "Conversation memory cleared." in captured.out
    assert "Goodbye!" in captured.out