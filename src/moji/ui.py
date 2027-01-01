"""Interactive browser UI launcher for playing against a trained moji checkpoint."""

from __future__ import annotations

import argparse
from typing import Sequence

import uvicorn
from mahjax.ui.app import create_app

from moji.checkpoint import load_actor_inference_fn


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play against a trained moji checkpoint in the browser.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .msgpack checkpoint file.")
    parser.add_argument("--name", default="Moji Pure-RL", help="Agent display name in the UI.")
    parser.add_argument("--env", default="red_4p", choices=["red_4p", "no_red_4p"], help="Mahjax env id.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    args = parser.parse_args(argv)

    _, act_fn, meta = load_actor_inference_fn(args.checkpoint, env_id=args.env)
    step_desc = f"arch={meta.get('arch', 'resnet')}, step={meta.get('step', '?')}, critic={meta.get('critic_mode', '?')}"
    app = create_app()
    app.state.registry.add_agent(
        name=args.name,
        act=act_fn,
        env_ids=(args.env,),
        description=f"Pure-RL checkpoint ({step_desc}) loaded from {args.checkpoint}",
        first=True,
    )
    print(f"Serving '{args.name}' ({step_desc}) at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
