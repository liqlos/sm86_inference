"""Read local replay histories without exporting text or token IDs."""
import argparse
import json
import os
import re
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    original = Tokenizer.from_file(str(args.source_model / "tokenizer.json"))
    target = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    text = original.decode(json.loads(args.history.read_text())["initial"])
    # Re-encode the text. The two models' token IDs are not interchangeable.
    text = text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    ids = target.encode(text, add_special_tokens=False).ids
    source = (args.model / "chat_template.jinja").read_text()
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        re.sub(r"{%-? (?:end)?generation -?%}", "", source)
    )
    bos = json.loads((args.model / "tokenizer_config.json").read_text())["bos_token"]
    request = (
        "Review this excerpt from a coding session. Identify the most important unresolved "
        "problem, cite evidence in the excerpt, and suggest a minimal change with tests."
    )
    marker = "CODING_EXCERPT"
    rendered = template.render(
        messages=[{"role": "user", "content": request + "\n\n" + marker + "\n\n" + request}],
        add_generation_prompt=True,
        bos_token=bos,
    )
    before, after = [target.encode(s, add_special_tokens=False).ids for s in rendered.split(marker)]
    for length, count in [(8192, 8), (32768, 1), (98304, 1)]:
        size = length - len(before) - len(after)
        assert size > 0 and len(ids) >= count * size
        with (args.output / f"gm-history-{length}.ids").open("x") as out:
            for i in range(count):
                start = len(ids) - (i + 1) * size
                tokens = before + ids[start:start + size] + after
                assert len(tokens) == length
                out.write(" ".join(map(str, tokens)) + "\n")
        print(length, count, "ok")


if __name__ == "__main__":
    main()
