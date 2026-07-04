"""Interactive streamed generation: mlx-lm's loop, our residency model."""
import gc
import sys

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from gemma_streaming.core.config import load_config
from gemma_streaming.core.dissect import dissect_cached
from gemma_streaming.system.footprint import phys_footprint
from gemma_streaming.core.residency import StreamedModel
from gemma_streaming.core.solver import parse_budget, plan_residency
from gemma_streaming.surgery import apply_reglu, attach_meters, resolve_surgery


def _load_model(model_id: str, ssd: list[int]):
    if ssd:
        cfg = load_config(model_id)
        return StreamedModel(cfg, ssd), ssd
    model, tokenizer = load(model_id)
    return _Dense(model, tokenizer), []


class _Dense:
    """Uniform shape with StreamedModel for the code below."""
    def __init__(self, model, tokenizer):
        self.inner = model
        self.tokenizer = tokenizer

    def __call__(self, *a, **kw):
        return self.inner(*a, **kw)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _prepare_model(model_id: str, *, budget: str | None = None,
                   ssd_layers: int | None = None, surgery: str | None = None):
    # A prior generation's model in this process leaves its weights in mlx's
    # Metal buffer pool; reclaim them to the OS before loading so footprint
    # readings reflect this run and repeated calls don't grow unbounded.
    gc.collect()
    mx.clear_cache()
    ssd: list[int] = []
    if budget is not None:
        cfg = load_config(model_id)
        ssd = plan_residency(dissect_cached(cfg), parse_budget(budget))
    elif ssd_layers:
        cfg = load_config(model_id)
        ssd = list(range(cfg.num_layers - ssd_layers, cfg.num_layers))

    model, ssd = _load_model(model_id, ssd)

    meter = None
    if surgery not in (None, "none"):
        cfg = load_config(model_id)
        indices = resolve_surgery(surgery, cfg.num_layers)
        apply_reglu(model.inner, cfg.layer_attr, indices)
        meter = attach_meters(model.inner, cfg.layer_attr, indices)
    return model, model.tokenizer, meter, len(ssd)


def run_generate(model_id: str, prompt: str, *, budget: str | None = None,
                 ssd_layers: int | None = None, surgery: str | None = None,
                 temp: float = 0.0, top_p: float = 0.0, min_p: float = 0.0,
                 max_tokens: int = 256, draft_id: str | None = None,
                 num_draft: int = 4, out=None) -> dict:
    emit = out or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
    model, tokenizer, meter, n_ssd = _prepare_model(
        model_id, budget=budget, ssd_layers=ssd_layers, surgery=surgery)

    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True)
    sampler = make_sampler(temp=temp, top_p=top_p, min_p=min_p)
    draft = load(draft_id)[0] if draft_id else None

    text, tps = [], 0.0
    peak = phys_footprint()
    for resp in stream_generate(model, tokenizer, chat_prompt,
                                max_tokens=max_tokens, sampler=sampler,
                                draft_model=draft, num_draft_tokens=num_draft):
        text.append(resp.text)
        emit(resp.text)
        tps = resp.generation_tps
        fp = phys_footprint()
        peak = max(peak, fp)
        zeros = f" | zeros {meter.mean:.2f}" if meter else ""
        sys.stderr.write(
            f"\r[{fp / 1e9:.2f} GB | {tps:.1f} tok/s{zeros}] ")
        sys.stderr.flush()
    sys.stderr.write("\n")
    return {"text": "".join(text), "generation_tps": tps,
            "footprint_peak": peak,
            "zero_frac_mean": meter.mean if meter else None,
            "n_ssd_layers": n_ssd}
