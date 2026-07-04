from types import SimpleNamespace

import gemma_streaming.inference.generate as gen


def test_run_generate_wires_sampler_and_draft(monkeypatch, tmp_path):
    calls = {}

    def fake_stream_generate(model, tokenizer, prompt, **kw):
        calls.update(kw)
        yield SimpleNamespace(text="hi", token=1, generation_tps=10.0,
                              finish_reason="stop")

    monkeypatch.setattr(gen, "stream_generate", fake_stream_generate)
    monkeypatch.setattr(gen, "make_sampler", lambda **kw: ("SAMPLER", kw))
    monkeypatch.setattr(gen, "_load_model", lambda model_id, ssd: (
        SimpleNamespace(tokenizer=SimpleNamespace(
            apply_chat_template=lambda msgs, add_generation_prompt: "P")), []))
    monkeypatch.setattr(gen, "phys_footprint", lambda: 1_000_000)

    out = gen.run_generate("fake/m", "hello", temp=0.7, top_p=0.9,
                           max_tokens=8, draft_id=None)
    assert out["text"] == "hi"
    assert calls["max_tokens"] == 8
    assert calls["sampler"][1]["temp"] == 0.7
    assert "draft_model" not in calls or calls["draft_model"] is None
