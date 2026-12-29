from types import SimpleNamespace
from unittest.mock import MagicMock

import data_loader


def _fake_completion(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def test_default_llm_model_is_gpt_oss_20b(monkeypatch):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert data_loader.get_llm_model() == "openai/gpt-oss-20b"


def test_llm_client_uses_configured_model(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("GROQ_REASONING_EFFORT", raising=False)

    mock_create = MagicMock(return_value=_fake_completion("grounded answer"))
    monkeypatch.setattr(data_loader.get_llm_client().chat.completions, "create", mock_create)

    answer = data_loader.generate_answer("Who?", ["Supratim is an engineer."])

    assert answer == "grounded answer"
    mock_create.assert_called_once()
    kwargs = mock_create.call_args.kwargs
    assert kwargs["model"] == "openai/gpt-oss-120b"
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["extra_body"] == {"include_reasoning": False}
    assert kwargs["messages"][0]["role"] == "user"


def test_reasoning_effort_can_be_overridden(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "medium")

    mock_create = MagicMock(return_value=_fake_completion("ok"))
    monkeypatch.setattr(data_loader.get_llm_client().chat.completions, "create", mock_create)

    data_loader.generate_answer("Q", ["context"])
    assert mock_create.call_args.kwargs["reasoning_effort"] == "medium"
