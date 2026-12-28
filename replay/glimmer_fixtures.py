"""Generate repeatable token-ID prompts from public QEngine 2.7.1 source files."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    cases = [
        (
            "code",
            args.source / "src/models/glimmer/attention_plan.h",
            [
                "Review this implementation for correctness.",
                "Explain how this scheduler handles memory.",
                "Identify concurrency risks and propose tests.",
                "Write a concise code review.",
            ],
        ),
        (
            "text",
            args.source / "docs/models/muse-glimmer-1.5.md",
            [
                "Summarize the design for an engineer.",
                "Explain the memory tradeoffs.",
                "Describe the practical limitations.",
                "Compare the execution modes.",
            ],
        ),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for kind, path, asks in cases:
        passage = path.read_text()
        for length in (512, 10240):
            lines = []
            for i in range(8):
                prefix = f"{asks[i % 4]} Example {i + 1}.\n"
                ids = tok.encode(prefix + passage * 30).ids
                if len(ids) < length:
                    raise ValueError(f"Not enough tokens in {path}")
                lines.append(" ".join(map(str, ids[:length])))
            (args.output / f"{kind}-{length}.ids").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
