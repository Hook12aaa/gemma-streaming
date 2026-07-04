import pytest

from gemma_streaming import cli


def test_generate_args_parse(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "require_apple_silicon", lambda: None)
    monkeypatch.setattr(cli, "run_generate",
                        lambda model_id, prompt, **kw: seen.update(
                            model_id=model_id, prompt=prompt, **kw) or {})
    cli.main(["generate", "hi there", "--memory-budget", "2G",
              "--surgery", "ranked:8", "--temp", "0.7"])
    assert seen["prompt"] == "hi there"
    assert seen["budget"] == "2G" and seen["surgery"] == "ranked:8"
    assert seen["temp"] == 0.7


def test_budget_and_layers_mutually_exclusive(monkeypatch, capsys):
    monkeypatch.setattr(cli, "require_apple_silicon", lambda: None)
    with pytest.raises(SystemExit):
        cli.main(["generate", "x", "--memory-budget", "2G", "--ssd-layers", "5"])


def test_chat_args_parse(monkeypatch):
    seen = {}

    class FakeSession:
        def __init__(self, model_id, **kw):
            seen.update(model_id=model_id, **kw)

    monkeypatch.setattr(cli, "require_apple_silicon", lambda: None)
    monkeypatch.setattr(cli, "ChatSession", FakeSession)
    monkeypatch.setattr(cli, "repl", lambda session, **kw: None)
    cli.main(["chat", "--memory-budget", "2G", "--surgery", "ranked:8",
              "--system", "be brief"])
    assert seen["budget"] == "2G" and seen["surgery"] == "ranked:8"
    assert seen["system"] == "be brief"
    assert seen["temp"] == 0.7 and seen["top_p"] == 0.95
    assert seen["max_tokens"] == 512
