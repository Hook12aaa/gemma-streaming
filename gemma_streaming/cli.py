"""gemma-streaming: run Gemma under a memory budget on Apple Silicon."""
import argparse

from gemma_streaming.system.platform import require_apple_silicon

DEFAULT_MODEL = "mlx-community/gemma-3-4b-it-qat-4bit"


def _lazy_run_generate(*a, **kw):
    from gemma_streaming.inference.generate import run_generate
    return run_generate(*a, **kw)


def _lazy_run_bench(*a, **kw):
    from gemma_streaming.inference.bench import run_bench
    return run_bench(*a, **kw)


def _lazy_chat_session(*a, **kw):
    from gemma_streaming.inference.chat import ChatSession as CS
    return CS(*a, **kw)


def _lazy_repl(*a, **kw):
    from gemma_streaming.inference.chat import repl as r
    return r(*a, **kw)


run_generate = _lazy_run_generate
run_bench = _lazy_run_bench
ChatSession = _lazy_chat_session
repl = _lazy_repl


def main(argv=None) -> None:
    require_apple_silicon()
    ap = argparse.ArgumentParser(prog="gemma-streaming")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup", help="download/resolve a model and repack shards")
    p_setup.add_argument("model_id", nargs="?", default=DEFAULT_MODEL)

    p_gen = sub.add_parser("generate", help="generate under a memory budget")
    p_gen.add_argument("prompt")
    p_gen.add_argument("--model", default=DEFAULT_MODEL)
    g = p_gen.add_mutually_exclusive_group()
    g.add_argument("--memory-budget", default=None)
    g.add_argument("--ssd-layers", type=int, default=None)
    p_gen.add_argument("--surgery", default=None)
    p_gen.add_argument("--temp", type=float, default=0.0)
    p_gen.add_argument("--top-p", type=float, default=0.0)
    p_gen.add_argument("--min-p", type=float, default=0.0)
    p_gen.add_argument("--max-tokens", type=int, default=256)
    p_gen.add_argument("--speculative", default=None, metavar="DRAFT_ID")
    p_gen.add_argument("--num-draft", type=int, default=4)

    p_bench = sub.add_parser("bench", help="reproducible benchmark (JSON out)")
    p_bench.add_argument("--model", default=DEFAULT_MODEL)
    p_bench.add_argument("--memory-budget", default=None)
    p_bench.add_argument("--surgery", default=None)
    p_bench.add_argument("--cold", action="store_true")
    p_bench.add_argument("--out", default=None)
    p_bench.add_argument("--speculative", default=None, metavar="DRAFT_ID")
    p_bench.add_argument("--num-draft", type=int, default=4)

    p_chat = sub.add_parser("chat", help="interactive streaming chat REPL")
    p_chat.add_argument("--model", default=DEFAULT_MODEL)
    gc_ = p_chat.add_mutually_exclusive_group()
    gc_.add_argument("--memory-budget", default=None)
    gc_.add_argument("--ssd-layers", type=int, default=None)
    p_chat.add_argument("--surgery", default=None)
    p_chat.add_argument("--system", default=None)
    p_chat.add_argument("--temp", type=float, default=0.7)
    p_chat.add_argument("--top-p", type=float, default=0.95)
    p_chat.add_argument("--min-p", type=float, default=0.0)
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.add_argument("--speculative", default=None, metavar="DRAFT_ID")
    p_chat.add_argument("--num-draft", type=int, default=4)

    args = ap.parse_args(argv)
    if args.cmd == "setup":
        from gemma_streaming.core.config import setup
        from gemma_streaming.core.dissect import dissect_cached
        from gemma_streaming.core.shards import repack
        cfg = setup(args.model_id)
        d = dissect_cached(cfg)
        repack(cfg)
        gb = d["total_bytes"] / 1e9
        print(f"{cfg.model_id}: {cfg.num_layers} layers, {gb:.2f} GB weights, ready")
    elif args.cmd == "generate":
        run_generate(args.model, args.prompt, budget=args.memory_budget,
                     ssd_layers=args.ssd_layers, surgery=args.surgery,
                     temp=args.temp, top_p=args.top_p, min_p=args.min_p,
                     max_tokens=args.max_tokens, draft_id=args.speculative,
                     num_draft=args.num_draft)
    elif args.cmd == "bench":
        out = run_bench(args.model, budget=args.memory_budget,
                        surgery=args.surgery, cold=args.cold,
                        out_path=args.out, draft_id=args.speculative,
                        num_draft=args.num_draft)
        print(f"\n{out['label']}: {out['decode_tps_mean']:.2f} tok/s, "
              f"{out['footprint_peak'] / 1e9:.2f} GB footprint "
              f"({out['regime']} cache)")
    elif args.cmd == "chat":
        session = ChatSession(args.model, budget=args.memory_budget,
                              ssd_layers=args.ssd_layers, surgery=args.surgery,
                              system=args.system, temp=args.temp,
                              top_p=args.top_p, min_p=args.min_p,
                              max_tokens=args.max_tokens,
                              draft_id=args.speculative,
                              num_draft=args.num_draft)
        repl(session)


if __name__ == "__main__":
    main()
