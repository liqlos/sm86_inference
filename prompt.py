"""One local greedy completion, using the same path as a single replay turn."""
import argparse
import json
import os
from pathlib import Path
import sys

from tokenizers import Tokenizer

from app import Template
from session_replay import Engine, config, measure, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--max-tokens", type=int, default=512)
    args = p.parse_args()
    text = sys.stdin.read()
    require(text.strip() and args.max_tokens > 0, "provide a prompt on stdin and a positive token budget")
    model = Path(os.environ["MODEL"])
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    rendered = Template(model / "chat_template.jinja").render([dict(role="user", content=text)], enable_thinking=False)
    ids = tok.encode(rendered, add_special_tokens=False).ids
    need = len(ids) + args.max_tokens + 1
    pool = max(8192, (need + 511) // 512 * 512)
    require(pool <= 524288, "prompt and output exceed the tested context")
    os.environ["FLASH_KV_POOL_TOKENS"] = str(pool)
    eos = json.loads((model / "generation_config.json").read_bytes())["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos])
    engine = Engine(str(model), devices="0", max_t=pool)
    try:
        require(engine.max_t >= need, "prompt and output exceed actual context")
        if args.arm != "native":
            require(engine.lib.sm86_arm(config(args.arm, 1, 0)) == 0, "selector")
        output, _, _, _ = measure(engine, ids, args.max_tokens, stops, False, False, None)
        print(tok.decode(output, skip_special_tokens=True), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
