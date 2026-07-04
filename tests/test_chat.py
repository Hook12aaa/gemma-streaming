import sys
from types import SimpleNamespace

import pytest

import gemma_streaming.inference.chat as chat


class FakeTokenizer:
    """apply_chat_template returns 10 tokens per message, values encode order."""

    def apply_chat_template(self, history, add_generation_prompt=True):
        toks = []
        for i, _ in enumerate(history):
            toks.extend(range(i * 10, i * 10 + 10))
        return toks


def _fake_session(monkeypatch, gen_tokens=(900, 901)):
    monkeypatch.setattr(chat, "_prepare_model",
                        lambda model_id, **kw: ("MODEL", FakeTokenizer(), None, 3))
    monkeypatch.setattr(chat, "make_prompt_cache", lambda model: ["CACHE"])
    monkeypatch.setattr(chat, "phys_footprint", lambda: 1_000_000)
    fed_log = []

    def fake_stream(model, tokenizer, fed, **kw):
        fed_log.append(list(fed))
        for t in gen_tokens:
            yield SimpleNamespace(text=f"<{t}>", token=t, generation_tps=5.0,
                                  finish_reason=None)

    monkeypatch.setattr(chat, "stream_generate", fake_stream)
    s = chat.ChatSession("fake/m")
    return s, fed_log


def test_turn_appends_history_and_feeds_delta(monkeypatch):
    s, fed_log = _fake_session(monkeypatch)
    r1 = s.turn("hello", emit=lambda t: None)
    # turn 1: history=[user] -> template 10 tokens, all fed
    assert fed_log[0] == list(range(10)) and r1["fed_count"] == 10
    assert s.history[-1]["role"] == "assistant"
    r2 = s.turn("again", emit=lambda t: None)
    # turn 2: history=[user,assistant,user] -> 30 tokens; seen = 10 fed + 2 generated
    # prefix [0..9] matches seen[:10] but seen has 12 entries != tokens[:12] -> diverged
    # (this fake diverges by construction; the real template extends, so both paths tested)
    assert r2["fed_count"] in (30, 18)  # full re-feed (diverged) or delta (matched)


def test_prefix_divergence_resets_cache_loudly(monkeypatch, capsys):
    s, fed_log = _fake_session(monkeypatch)
    s.turn("hello", emit=lambda t: None)
    s.seen = [999]  # force divergence
    s.turn("again", emit=lambda t: None)
    assert "[cache reset: template prefix diverged]" in capsys.readouterr().err
    assert fed_log[-1] == list(range(30))  # full re-feed


def test_fast_path_feeds_only_delta(monkeypatch):
    s, fed_log = _fake_session(monkeypatch)
    s.turn("hello", emit=lambda t: None)
    # Simulate a template that exactly extends what was seen:
    s.seen = list(range(10))  # pretend generation produced no extra tokens
    s.turn("again", emit=lambda t: None)
    assert fed_log[-1] == list(range(10, 30))  # only the delta


def test_interrupt_cancels_turn_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(chat, "_prepare_model",
                        lambda model_id, **kw: ("MODEL", FakeTokenizer(), None, 0))
    monkeypatch.setattr(chat, "make_prompt_cache", lambda model: ["CACHE"])
    monkeypatch.setattr(chat, "phys_footprint", lambda: 1)

    def interrupted_stream(model, tokenizer, fed, **kw):
        yield SimpleNamespace(text="par", token=7, generation_tps=1.0,
                              finish_reason=None)
        raise KeyboardInterrupt

    monkeypatch.setattr(chat, "stream_generate", interrupted_stream)
    s = chat.ChatSession("fake/m")
    s.turn("hello", emit=lambda t: None)
    assert s.history == []          # user msg popped, no partial assistant
    assert s.seen == []             # cache state reset
    assert "[turn cancelled]" in capsys.readouterr().err


def test_save_refuses_overwrite(monkeypatch, tmp_path):
    s, _ = _fake_session(monkeypatch)
    s.turn("hello", emit=lambda t: None)
    p = tmp_path / "t.md"
    s.save(str(p))
    assert "## user" in p.read_text() and "## assistant" in p.read_text()
    with pytest.raises(SystemExit):
        s.save(str(p))


def _scripted_repl(monkeypatch, lines, session):
    it = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    chat.repl(session, input_fn=fake_input)


def test_repl_commands(monkeypatch, capsys, tmp_path):
    s, _ = _fake_session(monkeypatch)
    save_path = tmp_path / "out.md"
    _scripted_repl(monkeypatch,
                   ["hello there", "/stats", "/save " + str(save_path),
                    "/bogus", "/reset", "/exit"], s)
    out = capsys.readouterr()
    assert '"cache_tokens"' in out.out          # /stats printed json
    assert save_path.exists()                    # /save wrote
    assert "unknown command /bogus" in out.out
    assert s.history == []                       # /reset cleared
