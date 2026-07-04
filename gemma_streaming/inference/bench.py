"""Reproducible benchmark: the research corpus, greedy decode, honest labels."""
import json
import sys
import time
from importlib import resources
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from gemma_streaming.core.config import load_config
from gemma_streaming.core.dissect import dissect_cached
from gemma_streaming.system.footprint import FootprintSampler
from gemma_streaming.inference.generate import _load_model
from gemma_streaming.core.solver import parse_budget, plan_residency
from gemma_streaming.surgery import apply_reglu, attach_meters, resolve_surgery


def _prompts() -> list[str]:
    with resources.files("gemma_streaming").joinpath(
            "data/bench_prompts.txt").open() as f:
        return [ln for ln in f.read().strip().splitlines() if ln]


def _load_for_bench(model_id: str, budget: str | None, surgery: str | None,
                    draft_id: str | None = None):
    ssd: list[int] = []
    if budget is not None:
        cfg = load_config(model_id)
        ssd = plan_residency(dissect_cached(cfg), parse_budget(budget))
    model, ssd = _load_model(model_id, ssd)
    meter = None
    if surgery not in (None, "none"):
        cfg = load_config(model_id)
        indices = resolve_surgery(surgery, cfg.num_layers)
        apply_reglu(model.inner, cfg.layer_attr, indices)
        meter = attach_meters(model.inner, cfg.layer_attr, indices)
    draft = load(draft_id)[0] if draft_id else None
    return model, model.tokenizer, len(ssd), meter, draft


def _generate_greedy(model, tokenizer, prompt: str, max_tokens: int) -> dict:
    ids = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)
    tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(tok)
    token_ids = [int(tok.item())]
    t0 = time.perf_counter()
    while len(token_ids) < max_tokens:
        logits = model(tok[None], cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(tok)
        token_ids.append(int(tok.item()))
    dt = time.perf_counter() - t0
    return {"token_ids": token_ids, "decode_tps": (len(token_ids) - 1) / dt}


def _generate_spec(model, tokenizer, draft, prompt: str, max_tokens: int,
                   num_draft: int) -> dict:
    ids = tokenizer.encode(prompt)
    sampler = make_sampler(temp=0.0)
    n_tokens, tps = 0, 0.0
    for resp in stream_generate(model, tokenizer, ids, max_tokens=max_tokens,
                                sampler=sampler, draft_model=draft,
                                num_draft_tokens=num_draft):
        n_tokens += 1
        tps = resp.generation_tps
    return {"n_tokens": n_tokens, "decode_tps": tps}


def run_bench(model_id: str, *, budget: str | None = None,
              surgery: str | None = None, cold: bool = False,
              max_tokens: int = 128, out_path: Path | None = None,
              draft_id: str | None = None, num_draft: int = 4) -> dict:
    if cold:
        print("COLD regime: in another terminal run `sudo purge`, then press "
              "Enter here. (Purge drops the page cache so streamed reads hit "
              "the SSD for real.)", file=sys.stderr)
        input()
    model, tokenizer, n_ssd, meter, draft = _load_for_bench(
        model_id, budget, surgery, draft_id)
    sampler = FootprintSampler()
    sampler.start()
    if draft is not None:
        runs = [_generate_spec(model, tokenizer, draft, p, max_tokens, num_draft)
                for p in _prompts()]
    else:
        runs = [_generate_greedy(model, tokenizer, p, max_tokens)
                for p in _prompts()]
    mem = sampler.stop()
    label = f"{'cold' if cold else 'warm'}_ssd{n_ssd}" + (
        f"_{surgery}" if surgery not in (None, "none") else "") + (
        f"_spec{num_draft}" if draft_id else "")
    out = {"label": label, "regime": "cold" if cold else "warm",
           "decode_tps_mean": sum(r["decode_tps"] for r in runs) / len(runs),
           "footprint_peak": mem["footprint_peak"],
           "disk_read_bytes": mem["disk_read_bytes"],
           "n_ssd_layers": n_ssd,
           "zero_frac_mean": meter.mean if meter else None,
           "runs": runs}
    if draft_id:
        out["draft_id"] = draft_id
        out["num_draft"] = num_draft
    path = Path(out_path) if out_path else Path(f"bench_{label}.json")
    path.write_text(json.dumps(out, indent=2))
    return out
