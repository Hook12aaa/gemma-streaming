import json
from types import SimpleNamespace

import gemma_streaming.inference.bench as bench


def test_run_bench_shape(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "_generate_greedy",
                        lambda model, tok, prompt, max_tokens:
                        {"token_ids": [1, 2], "decode_tps": 20.0})
    monkeypatch.setattr(bench, "_load_for_bench",
                        lambda model_id, budget, surgery, draft_id=None:
                        (object(), object(), 4, None, None))
    monkeypatch.setattr(bench, "FootprintSampler", _FakeSampler)
    out = bench.run_bench("fake/m", budget="2G",
                          out_path=tmp_path / "r.json", max_tokens=4)
    assert out["regime"] == "warm" and out["n_ssd_layers"] == 4
    assert len(out["runs"]) == 5
    assert json.loads((tmp_path / "r.json").read_text())["decode_tps_mean"] == 20.0
    assert "draft_id" not in out


def test_run_bench_speculative_routes(monkeypatch, tmp_path):
    draft = object()

    def _no_greedy(*a, **kw):
        raise AssertionError("greedy path used when a draft is present")

    seen = {}

    def _spec(model, tok, draft, prompt, max_tokens, num_draft):
        seen["draft"], seen["num_draft"] = draft, num_draft
        return {"n_tokens": 6, "decode_tps": 30.0}

    monkeypatch.setattr(bench, "_generate_greedy", _no_greedy)
    monkeypatch.setattr(bench, "_generate_spec", _spec)
    monkeypatch.setattr(bench, "_load_for_bench",
                        lambda model_id, budget, surgery, draft_id=None:
                        (object(), object(), 26, None, draft))
    monkeypatch.setattr(bench, "FootprintSampler", _FakeSampler)
    out = bench.run_bench("fake/m", budget="2G", draft_id="fake/draft",
                          num_draft=4, out_path=tmp_path / "s.json", max_tokens=6)
    assert seen["draft"] is draft and seen["num_draft"] == 4
    assert out["label"].endswith("_spec4")
    assert out["draft_id"] == "fake/draft" and out["num_draft"] == 4
    assert out["decode_tps_mean"] == 30.0


class _FakeSampler:
    def start(self):
        pass

    def stop(self):
        return {"footprint_peak": 1, "samples": [], "disk_read_bytes": 2}
