import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

MODEL = "mlx-community/gemma-3-4b-it-qat-4bit"

_ISOLATED = (
    "import json, sys; from gemma_streaming.inference.generate import run_generate; "
    "kw = json.load(sys.stdin); "
    "r = run_generate(kw.pop('model'), kw.pop('prompt'), out=lambda s: None, **kw); "
    "print('RESULT' + json.dumps({k: r[k] for k in "
    "('n_ssd_layers', 'footprint_peak', 'text', 'zero_frac_mean')}))"
)


def _isolated_generate(prompt, **kwargs):
    # Run one generation in a fresh process. phys_footprint counts the safetensors
    # mmap's file-backed pages, which mlx does not reclaim (active/cache both read
    # zero yet the footprint stays up); across the suite's in-process model loads
    # that residue accumulates and would inflate an absolute-footprint assertion.
    payload = json.dumps({"model": MODEL, "prompt": prompt, **kwargs})
    p = subprocess.run([sys.executable, "-c", _ISOLATED], input=payload,
                       capture_output=True, text=True)
    assert p.returncode == 0, f"isolated generate failed:\n{p.stderr}"
    line = next(l for l in p.stdout.splitlines() if l.startswith("RESULT"))
    return json.loads(line[len("RESULT"):])


@pytest.fixture(scope="module")
def cfg():
    from gemma_streaming.core.config import setup
    from gemma_streaming.core.shards import repack
    c = setup(MODEL)
    repack(c)
    return c


def test_setup_discovers_gemma3(cfg):
    assert cfg.num_layers == 34
    assert cfg.layer_attr == "language_model.model.layers"


def test_streamed_matches_dense_greedy(cfg):
    from gemma_streaming.inference.generate import run_generate
    dense = run_generate(MODEL, "Name three planets.", max_tokens=32,
                         out=lambda s: None)
    streamed = run_generate(MODEL, "Name three planets.", ssd_layers=12,
                            max_tokens=32, out=lambda s: None)
    assert dense["text"] == streamed["text"]  # byte-identical at temp 0


def test_budget_honored_within_tolerance(cfg):
    r = _isolated_generate("Say hello.", budget="2G", max_tokens=16)
    assert r["n_ssd_layers"] > 0
    # Staged per-layer eviction bounds the decode peak: measured ~1.92G in a
    # clean process < the 2G budget + tolerance. Isolated via _isolated_generate.
    assert r["footprint_peak"] < 2.3e9


def test_speculative_identity_at_temp0(cfg):
    from gemma_streaming.inference.generate import run_generate
    plain = run_generate(MODEL, "Name three planets.", ssd_layers=12,
                         max_tokens=32, out=lambda s: None)
    spec = run_generate(MODEL, "Name three planets.", ssd_layers=12,
                        max_tokens=32, out=lambda s: None,
                        draft_id="mlx-community/gemma-3-1b-it-qat-4bit")
    assert plain["text"] == spec["text"]


def test_surgery_zero_frac_matches_research(cfg):
    from gemma_streaming.inference.generate import run_generate
    r = run_generate(MODEL, "Explain gravity briefly.", surgery="ranked:8",
                     max_tokens=32, out=lambda s: None)
    assert r["zero_frac_mean"] is not None
    assert 0.60 < r["zero_frac_mean"] < 0.99  # research measured ~0.71-0.96


def test_surgery_composes_with_streaming(cfg):
    from gemma_streaming.inference.generate import run_generate
    r = run_generate(MODEL, "Name three planets.", ssd_layers=12,
                     surgery="ranked:8", max_tokens=24, out=lambda s: None)
    assert r["zero_frac_mean"] is not None and r["zero_frac_mean"] > 0.5
    assert r["n_ssd_layers"] == 12


def test_bench_json_schema(cfg, tmp_path):
    from gemma_streaming.inference.bench import run_bench
    out = run_bench(MODEL, budget="2G", max_tokens=16,
                    out_path=tmp_path / "b.json")
    d = json.loads((tmp_path / "b.json").read_text())
    for key in ("label", "regime", "decode_tps_mean", "footprint_peak",
                "disk_read_bytes", "n_ssd_layers", "runs"):
        assert key in d
    assert d["regime"] == "warm"


def test_chat_cache_reuse_and_correctness(cfg):
    from gemma_streaming.inference.chat import ChatSession
    s = ChatSession(MODEL, ssd_layers=12, temp=0.0, max_tokens=24)
    s.turn("Name one planet.", emit=lambda t: None)
    full_t2 = list(s.tokenizer.apply_chat_template(
        s.history + [{"role": "user", "content": "Name another one."}],
        add_generation_prompt=True))
    r2 = s.turn("Name another one.", emit=lambda t: None)
    assert r2["fed_count"] < len(full_t2)      # cache genuinely reused

    # correctness: forced full re-prefill of the same history byte-matches
    s2 = ChatSession(MODEL, ssd_layers=12, temp=0.0, max_tokens=24)
    s2.turn("Name one planet.", emit=lambda t: None)
    s2.seen = [-1]                              # force the fallback path
    r2b = s2.turn("Name another one.", emit=lambda t: None)
    assert r2b["text"] == r2["text"]
