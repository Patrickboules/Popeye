"""Command line entry point.

    python -m gym_harness chat                     # default model (see presets.py)
    python -m gym_harness serve --port 8000
    python -m gym_harness chat  --model popeye     # the small Popeye model (v2)
    python -m gym_harness chat  --model popeye-v1  # the earlier Popeye LoRA
    python -m gym_harness chat  --model echo        # no model, to try the pipeline
"""
from __future__ import annotations

import argparse
import logging
import os

from .adapters import build_adapter
from .harness import Harness, HarnessConfig
from .presets import DEFAULT, config_for
from .tools import WorkoutStore


def settings(args) -> tuple[str, HarnessConfig]:
    """The model spec and harness settings for parsed command-line arguments."""
    return config_for(args.model, template=args.template, answer_policy=args.policy,
                      allow_model_tool_calls=args.model_tools, max_history_turns=args.history,
                      context_in_prompt=args.context_in_prompt, max_new_tokens=args.max_new_tokens,
                      temperature=args.temperature, repetition_penalty=args.repetition_penalty)


def build(args) -> Harness:
    spec, cfg = settings(args)
    cfg.trace_file = args.trace
    return Harness(build_adapter(spec), cfg, store=WorkoutStore(args.db))


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gym_harness",
                                epilog="Settings you leave out come from the model's preset in presets.py.")
    p.add_argument("command", choices=["chat", "serve"])
    p.add_argument("--model", default=os.environ.get("GYM_MODEL", DEFAULT),
                   help="qwen | popeye | popeye-v1 | echo | lora:<adapter> | cad:<path>[@revision] | hf:<path> | hf-4bit:<path> | "
                        "http:<url> | http-simple:<url> | py:<module:function>")
    p.add_argument("--template", default=os.environ.get("GYM_TEMPLATE"),
                   help="plain (### User / ### Assistant, best fit for Popeye v1), popeye (the same with a ### Context "
                        "block, for Popeye v2), chat (tokenizer chat template), or a format string")
    p.add_argument("--policy", choices=["grounded", "model", "agent"],
                   help="grounded: answer from tools and the knowledge base when they cover the question; "
                        "model: always let the model write the reply; "
                        "agent: the model also decides which tools to use")
    p.add_argument("--db", default="workouts.db")
    p.add_argument("--trace", default="traces.jsonl")
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--repetition-penalty", type=float)
    p.add_argument("--history", type=int,
                   help="past exchanges to show the model (Popeye was trained single-turn)")
    p.add_argument("--context-in-prompt", action=argparse.BooleanOptionalAction,
                   help="put tool results and knowledge notes in the model prompt")
    p.add_argument("--temperature", type=float)
    p.add_argument("--model-tools", action=argparse.BooleanOptionalAction,
                   help="show the model the tool list and let it emit <tool> calls (off by default: Popeye "
                        "wasn't trained for them and has a 1024-token context)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p


def main():
    args = make_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    h = build(args)
    if args.command == "serve":
        from .server import make_server
        srv = make_server(h, args.host, args.port)
        print(f"Popeye is up at http://{args.host}:{args.port}")
        srv.serve_forever()
    else:
        s = h.session("cli")
        print("Popeye coach. Type 'quit' to exit.")
        while True:
            try:
                msg = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if msg.lower() in ("quit", "exit"):
                break
            if msg:
                print("popeye>", s.send(msg).reply)


if __name__ == "__main__":
    main()
