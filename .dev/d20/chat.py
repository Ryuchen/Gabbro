import argparse
import asyncio

from common20 import D
from control import mode_context
from engine import session


async def main(args):
    assert (D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp").is_dir()
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        lm._omlx_mtp_depth = 2
        lm._omlx_mtp_depth_fixed = False
        with mode_context(args.mode):
            result = await e.chat(
                messages=[dict(role="user", content=args.prompt)],
                temperature=0.0,
                presence_penalty=0.0,
                repetition_penalty=1.0,
                max_tokens=args.tokens,
                chat_template_kwargs={"enable_thinking": False},
                skip_cache_store=True,
            )
        print(result.text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--mode", choices=("base", "both", "paired", "batch"), default="both"
    )
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    if args.tokens < 1 or not args.prompt.strip():
        parser.error("Expect a non-empty prompt and positive token count")
    asyncio.run(main(args))
