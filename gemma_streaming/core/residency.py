"""RAM-resident layers stay loaded; SSD-assigned layers materialize from lazy
mx.load handles inside the forward and are evicted the moment they are used, so
the decode-time physical footprint is bounded by the resident set plus one
streamed layer. Eviction is per LAYER: a streamed layer's forward forces an eval
boundary on its output and its KV-cache update, which drops every reference to
that layer's weights before the next streamed layer loads. Speculative verify
still amortizes each layer's single load over its k+1 positions, because a layer
loads once per forward regardless of how many positions that forward carries."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from gemma_streaming.core.config import ModelConfig
from gemma_streaming.core.shards import repack, shard_path


def _get_layers(model, layer_attr: str):
    obj = model
    for part in layer_attr.split("."):
        obj = getattr(obj, part)
    return obj


def _validate_indices(indices: list[int], num_layers: int) -> list[int]:
    out = sorted(indices)
    if len(set(out)) != len(out):
        raise SystemExit(f"duplicate SSD layer indices: {indices}")
    if out and not (0 <= out[0] and out[-1] < num_layers):
        raise SystemExit(f"SSD layer indices out of range 0..{num_layers - 1}: {indices}")
    return out


def _leaves(x):
    if isinstance(x, (list, tuple)):
        for e in x:
            yield from _leaves(e)
    else:
        yield x


def _cache_arrays(cache) -> tuple:
    if cache is None:
        return ()
    return tuple(a for a in _leaves(cache.state) if isinstance(a, mx.array))


class StreamedModel(nn.Module):
    def __init__(self, cfg: ModelConfig, ssd_indices: list[int]):
        super().__init__()
        from mlx_lm import load
        self.inner, self.tokenizer = load(cfg.model_id)
        self.cfg = cfg
        self.ssd_indices = _validate_indices(ssd_indices, cfg.num_layers)
        repack(cfg)
        self._install_lazy_all()
        self._stage_ssd_layers()

    @property
    def layers(self):
        return _get_layers(self.inner, self.cfg.layer_attr)

    def make_cache(self):
        assert hasattr(self.inner, "make_cache"), "inner model lacks make_cache"
        return self.inner.make_cache()

    def _install_lazy(self, idx: int) -> None:
        prefix = f"{self.cfg.layer_attr}.{idx}."
        shard = mx.load(str(shard_path(self.cfg, idx)))
        local = [(k[len(prefix):], v) for k, v in shard.items()]
        layer = self.layers[idx]
        expected = {k for k, _ in tree_flatten(layer.parameters())}
        got = {k for k, _ in local}
        assert got == expected, (
            f"layer {idx} shard/param key mismatch: "
            f"missing={sorted(expected - got)} extra={sorted(got - expected)}")
        layer.update(tree_unflatten(local))

    def _install_lazy_all(self) -> None:
        for idx in self.ssd_indices:
            self._install_lazy(idx)
        mx.clear_cache()

    def _stage_ssd_layers(self) -> None:
        # Re-type each SSD layer to a subclass whose forward self-evicts. Only
        # __call__ changes; every parameter and submodule (so surgery's .mlp and
        # the shard key-match) is untouched. The closure captures the frozen cfg
        # and an id->index map of plain ints, never the StreamedModel itself, so
        # no reference cycle keeps a finished model (and its ~GBs) alive.
        if not self.ssd_indices:
            return
        cfg = self.cfg
        layers = self.layers
        base = type(layers[self.ssd_indices[0]])
        idx_of = {id(layers[i]): i for i in self.ssd_indices}

        def reinstall_lazy(layer, idx: int) -> None:
            prefix = f"{cfg.layer_attr}.{idx}."
            shard = mx.load(str(shard_path(cfg, idx)))
            layer.update(tree_unflatten(
                [(k[len(prefix):], v) for k, v in shard.items()]))

        class _StagedBlock(base):
            def __call__(self, x, *args, **kwargs):
                out = base.__call__(self, x, *args, **kwargs)
                cache = kwargs.get("cache")
                if cache is None:
                    for a in args:
                        if hasattr(a, "state"):
                            cache = a
                            break
                mx.eval(out, *_cache_arrays(cache))
                reinstall_lazy(self, idx_of[id(self)])
                return out

        for i in self.ssd_indices:
            layers[i].__class__ = _StagedBlock

    def __call__(self, inputs, cache=None, **kwargs):
        return self.inner(inputs, cache=cache, **kwargs)
