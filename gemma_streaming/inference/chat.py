"""Multi-turn streaming REPL session: persistent KV cache, prefix-delta feeding."""
import json
import sys
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from gemma_streaming.system.footprint import phys_footprint
from gemma_streaming.inference.generate import _prepare_model


class ChatSession:
    def __init__(self, model_id: str, *, budget: str | None = None,
                 ssd_layers: int | None = None, surgery: str | None = None,
                 system: str | None = None, temp: float = 0.7,
                 top_p: float = 0.95, min_p: float = 0.0,
                 max_tokens: int = 512, draft_id: str | None = None,
                 num_draft: int = 4):
        self.model, self.tokenizer, self.meter, self.n_ssd = _prepare_model(
            model_id, budget=budget, ssd_layers=ssd_layers, surgery=surgery)
        self.draft = load(draft_id)[0] if draft_id else None
        self.num_draft = num_draft
        self.system = system
        self.sampler = make_sampler(temp=temp, top_p=top_p, min_p=min_p)
        self.max_tokens = max_tokens
        self.peak = phys_footprint()
        self.last_tps = 0.0
        self.history: list[dict] = []
        self.cache = None
        self.seen: list[int] = []
        self.reset()

    def reset(self) -> None:
        self.history = ([{"role": "system", "content": self.system}]
                        if self.system else [])
        self.cache = make_prompt_cache(self.model)
        self.seen = []

    def _reset_cache_only(self) -> None:
        self.cache = make_prompt_cache(self.model)
        self.seen = []

    def turn(self, user_text: str, emit=None) -> dict:
        emit = emit or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        self.history.append({"role": "user", "content": user_text})
        tokens = list(self.tokenizer.apply_chat_template(
            self.history, add_generation_prompt=True))
        if tokens[:len(self.seen)] == self.seen:
            fed = tokens[len(self.seen):]
        else:
            sys.stderr.write("[cache reset: template prefix diverged]\n")
            self._reset_cache_only()
            fed = tokens

        reply, gen_ids = [], []
        try:
            for resp in stream_generate(self.model, self.tokenizer, fed,
                                        max_tokens=self.max_tokens,
                                        sampler=self.sampler,
                                        draft_model=self.draft,
                                        num_draft_tokens=self.num_draft,
                                        prompt_cache=self.cache):
                reply.append(resp.text)
                gen_ids.append(resp.token)
                emit(resp.text)
                self.last_tps = resp.generation_tps
                fp = phys_footprint()
                self.peak = max(self.peak, fp)
                zeros = f" | zeros {self.meter.mean:.2f}" if self.meter else ""
                sys.stderr.write(
                    f"\r[{fp / 1e9:.2f} GB | {self.last_tps:.1f} tok/s{zeros}] ")
                sys.stderr.flush()
        except KeyboardInterrupt:
            # Cancel the turn: the cache now holds tokens self.seen doesn't
            # know about, so it must be rebuilt; the aborted question leaves
            # history so the user can re-ask cleanly.
            self.history.pop()
            self._reset_cache_only()
            sys.stderr.write("\n[turn cancelled]\n")
            return {"text": "".join(reply), "fed_count": len(fed)}
        sys.stderr.write("\n")

        self.history.append({"role": "assistant", "content": "".join(reply)})
        self.seen = tokens + gen_ids
        return {"text": "".join(reply), "fed_count": len(fed)}

    def stats(self) -> dict:
        return {"footprint_now": phys_footprint(),
                "footprint_peak": self.peak,
                "last_tps": self.last_tps,
                "zero_frac_mean": self.meter.mean if self.meter else None,
                "n_ssd_layers": self.n_ssd,
                "cache_tokens": len(self.seen),
                "turns": sum(1 for m in self.history
                             if m["role"] == "assistant")}

    def save(self, path: str) -> None:
        p = Path(path)
        if p.exists():
            raise SystemExit(f"refusing to overwrite existing file: {p}")
        lines = []
        for m in self.history:
            lines.append(f"## {m['role']}\n\n{m['content']}\n")
        p.write_text("\n".join(lines))


def repl(session: ChatSession, input_fn=input) -> None:
    sys.stderr.write("gemma-streaming chat: /exit /reset /stats /save <file>\n")
    while True:
        try:
            line = input_fn("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd == "/exit":
                break
            elif cmd == "/reset":
                session.reset()
                print("[conversation reset]")
            elif cmd == "/stats":
                print(json.dumps(session.stats(), indent=2))
            elif cmd == "/save":
                if not arg:
                    print("usage: /save <file>")
                else:
                    try:
                        session.save(arg)
                        print(f"[saved {arg}]")
                    except SystemExit as e:
                        print(e)
            else:
                print(f"unknown command {cmd}")
            continue
        sys.stdout.write("assistant> ")
        sys.stdout.flush()
        session.turn(line)
        print()
    s = session.stats()
    sys.stderr.write(
        f"bye. peak {s['footprint_peak'] / 1e9:.2f} GB, "
        f"last {s['last_tps']:.1f} tok/s, {s['turns']} turns\n")
