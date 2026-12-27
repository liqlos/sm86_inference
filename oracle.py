import json
import os
import struct
import sys
from pathlib import Path

from tokenizers import Tokenizer

from decode import Engine, require
from sweep import config, prompts


def main():
    mode, dest, *arms = sys.argv[1:]
    require(mode in ("record", "check"), mode)
    bsz = list(map(int, os.environ.get("BATCHES", "1,4,6,8").split(",")))
    steps = int(os.environ.get("STEPS", 128))
    context = int(os.environ.get("CONTEXT", 0))
    model = os.environ["MODEL"]
    ids = prompts(Tokenizer.from_file(model + "/tokenizer.json"), context)
    require(len(arms) in (0, 1, len(bsz)), "one arm or one per batch size")
    require(mode != "record" or not arms, "record using the installed library")
    require(steps > 0 and context + steps < 4096, "use shorter generation")
    engine = Engine(model, devices="0", max_t=4096)

    try:
        with Path(dest).open("wb" if mode == "record" else "rb") as f:
            def compare(data, label):
                if mode == "record":
                    f.write(data)
                else:
                    gold = f.read(len(data))
                    require(len(gold) == len(data), "short reference")
                    if gold != data:
                        k = next(i for i, (a, b) in enumerate(zip(data, gold)) if a != b)
                        raise RuntimeError(f"{label} byte {k}, expected {gold[k]:02x}, got {data[k]:02x}")

            for i, b in enumerate(bsz):
                arm = arms[i % len(arms)] if arms else "native"
                if arms:
                    require(engine.lib.sm86_arm(config(arm, i + 1, 0)) == 0, arm)
                slots = []
                start = f.tell()
                for j in range(b):
                    engine.set_sampling(0.0, seed=10 + j)
                    first, _, slot = engine.start(ids[j], k=0, affinity=j + 1)
                    engine.set_no_lookup(slot)
                    engine.mask_buffer(slot).fill(0xFFFFFFFF)
                    engine.constrain(slot)
                    engine.capture_logits(slot)
                    require(engine.logits_batched(slot), "batched scores unavailable")
                    slots.append(slot)
                    compare(struct.pack("<i", first), f"batch {b} row {j} first token")
                for step in range(steps):
                    chunks = engine.step_batch(slots)
                    require(len(chunks) == b and all(len(c) == 1 for c in chunks), "one token per slot")
                    for j, slot in enumerate(slots):
                        ids64, scores, lse = engine.logits_top(slot, 0)
                        require(len(ids64) == len(scores) == 64, "expected top 64")
                        label = f"batch {b} row {j} step {step}"
                        compare(struct.pack("<i", chunks[j][0]), label + " token")
                        compare(ids64.tobytes(), label + " IDs")
                        compare(scores.tobytes(), label + " scores")
                        compare(struct.pack("<d", lse), label + " LSE")
                for slot in slots:
                    engine.release(slot)
                print("ORACLE", json.dumps(dict(mode=mode, arm=arm, batch=b, steps=steps, context=context,
                                               top64_rows=steps * b, bytes=f.tell() - start)))
            require(mode == "record" or not f.read(1), "unused reference rows")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
