"""Select contiguous OpenCode tool-use windows locally. Treat the output like raw transcripts."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics as stats

from jinja2 import Environment
from tokenizers import Tokenizer


def distribution(values):
    values = sorted(values)
    return [values[round(p * (len(values) - 1))] for p in (.1, .25, .5, .75, .9, .99)]


def profile(db, cutoff):
    cohorts = defaultdict(list)
    counts = defaultdict(int)
    for sid, main, status, raw in db.execute("""
        SELECT m.session_id, s.parent_id IS NULL, json_extract(m.data,'$.finish'), json_extract(m.data,'$.tokens')
        FROM session_message m JOIN session_v2 s ON s.id=m.session_id
        WHERE m.type='assistant' AND m.time_created<=?""", (cutoff,)):
        counts[status] += 1
        t = json.loads(raw or '{}')
        cache = t.get("cache") or {}
        hit = cache.get("read", 0)
        fresh = t.get("input", 0) + cache.get("write", 0)
        out = t.get("output", 0)
        if not out or not fresh + hit:
            continue
        row = (sid, fresh + hit, fresh, out, out + t.get("reasoning", 0), hit)
        cohorts["all"].append(row)
        if main:
            cohorts["main"].append(row)
    print(json.dumps(dict(cutoff=cutoff, finish=counts)))
    for cohort, rows in cohorts.items():
        ids, context, new, out, billed, hits = zip(*rows)
        print(json.dumps(dict(cohort=cohort, threads=len(set(ids)), turns=len(rows),
                              context=distribution(context), fresh=distribution(new),
                              public_output=distribution(out), output_plus_reasoning=distribution(billed),
                              cached_turns=sum(x > 0 for x in hits),
                              under={n: sum(c <= n for c in context) for n in (65536, 131072, 196608, 262144)})))
    return cohorts["main"]


PRIVATE = re.compile(r"(?i)(?:credentials?\.json|\.pem\b|\.env\b|keychain|api[_ -]?key|access[_ -]?token|"
                     r"secret|passwd|password|authorization|private.key|cookie|bearer\b|gh[pousr]_|github_pat_|"
                     r"\bsk-[\w-]{10}|BEGIN [\w ]+KEY|\b(?:ssh|scp|rsync|curl)\s)")
IDENTIFIER = re.compile(r"(?:https?://\S+|[A-Za-z0-9._+-]+@[\w.-]+\.\w+|/(?:Users|home)/[^/\s]+|"
                        r"(?<!\w)(?:\d{1,3}\.){3}\d{1,3}\b|[A-Za-z0-9_+/=-]{36,})")
TOOLS = ("read", "edit", "shell", "write", "grep", "glob")
FILTERED = "[omitted]"


def clean(text):
    if not text or PRIVATE.search(text):
        return FILTERED
    return IDENTIFIER.sub("[id]", text).replace("<|", "< |").replace("<think>", "< think>").replace("</think>", "< /think>")


def messages(db, sid, cutoff):
    pending = []
    for mid, typ, raw in db.execute("""
      SELECT id,type,CASE WHEN type='user' THEN json_extract(data,'$.text')
                          WHEN type='assistant' THEN json_extract(data,'$.tokens') END
      FROM session_message WHERE session_id=? AND time_created<=? ORDER BY seq""", (sid, cutoff)):
        if typ == "compaction":
            yield None
            pending = []
        if typ == "user":
            pending.append(dict(role="user", content=clean(raw)))
        if typ != "assistant":
            continue
        t = json.loads(raw or '{}')
        calls, text, results = [], [], []
        for kind, data in db.execute("""
                SELECT type,data FROM session_part WHERE message_id=? AND session_id=?
                AND type IN ('tool','text') ORDER BY ordinal""", (mid, sid)):
            part = json.loads(data)
            if kind == "text":
                text.append(clean(part.get("text")))
                continue
            if part.get("name") not in TOOLS:
                continue
            state = part.get("state") or {}
            args = state.get("input") or {}
            if not isinstance(args, dict) or PRIVATE.search(json.dumps(args)):
                continue
            args = {k: clean(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                    for k, v in args.items() if k.isidentifier()}
            result = "\n".join(x["text"] for x in state.get("content") or []
                               if isinstance(x, dict) and x.get("type") == "text" and x.get("text"))
            calls.append(dict(name=part["name"], arguments=args))
            results.append(dict(role="tool", content=clean(result)))
        if not calls and not text:
            continue
        yield pending, dict(role="assistant", content="\n".join(text), tool_calls=calls), t
        pending = results


def renderer(model):
    env = Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
    source = (model / "chat_template.jinja").read_text()
    source = source.replace("{%- generation -%}", "{%- if true -%}").replace("{%- endgeneration -%}", "{%- endif -%}")
    template = env.from_string(source)
    def render(msgs, gen=False, tools=None):
        return template.render(messages=msgs, tools=tools, add_generation_prompt=gen, enable_thinking=False)
    head = render([])
    tail = render([], True)[len(head):]
    specs = [dict(name=t, parameters={"type": "object"}) for t in TOOLS]
    intro = render([dict(role="system", content="You are a coding assistant. Continue the repository work using the available tools.")], tools=specs)
    return lambda msgs: render(msgs)[len(head):], intro, tail


def collect(db, cutoff, source, model, turns, targets, medians, history=False):
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    encode = lambda txt: tok.encode(txt, add_special_tokens=False).ids
    render, intro, tail = renderer(model)
    intro_ids = encode(intro)
    candidates = defaultdict(list)
    sids = db.execute("""
        SELECT s.id,count(*) FROM session_v2 s JOIN session_message m ON m.session_id=s.id
        WHERE s.parent_id IS NULL AND s.directory IN (SELECT value FROM json_each(?)) AND m.type='assistant' AND m.time_created<=?
        GROUP BY s.id ORDER BY MIN(m.time_created),s.id""",
                      (json.dumps([str(path.resolve()) for path in source]), cutoff)).fetchall()
    # The historical ordinal excludes short sessions and depends on --turns.
    eligible = [(i, sid) for i, (sid, n) in enumerate(sids) if n >= turns + 1]
    for number, (thread, sid) in enumerate(eligible):
        prefix, rows = list(intro_ids), []
        segment = 0
        for step, item in enumerate(messages(db, sid, cutoff)):
            if item is None:
                segment += 1
                prefix, rows = list(intro_ids), []
                continue
            inc, assistant, t = item
            if not inc or not t.get("output") or all(m["content"] == FILTERED for m in inc):
                rows = []
            else:
                new = encode(render(inc) + tail)
                cap = t["output"] + t.get("reasoning", 0)
                rows.append(dict(pos=len(prefix), new=new, cap=cap, visible=t["output"]))
            prefix.extend(encode(render(inc + [assistant])))
            if len(rows) < turns:
                continue
            window = rows[-turns:]
            opening = window[0]["pos"] + len(window[0]["new"])
            if opening > max(targets) * 1.12:
                rows = []
                continue
            caps = [r["cap"] for r in window]
            extras = [len(r["new"]) for r in window[1:]]
            if min(caps) < 16 or max(caps) > 4096:
                continue
            bound = opening + sum(caps) + sum(extras) + 3 * turns
            for target, pool in targets.items():
                if bound > pool - 512 or abs(opening - target) > target * .10:
                    continue
                dist = (6 * abs(math.log(opening / target))
                        + abs(math.log(stats.median(extras) / medians[0]))
                        + abs(math.log(stats.median(caps) / medians[1]))
                        + .5 * abs(math.log(stats.median(r["visible"] for r in window) / medians[2])))
                candidates[target].append((dist, number, prefix, window, thread, segment, step))
    used = set()
    for target, pool in targets.items():
        options = sorted(candidates[target], key=lambda row: row[0])
        if not options:
            print(json.dumps(dict(target=target, missing=True)))
            continue
        dist, num, prefix, window, thread, segment, step = next((c for c in options if c[1] not in used), options[0])
        used.add(num)
        initial = prefix[:window[0]["pos"]] + window[0]["new"]
        caps = [r["cap"] for r in window]
        inc = [r["new"] for r in window[1:]]
        visible = [r["visible"] for r in window]
        print(json.dumps(dict(target=target, pool=pool, eligible=len(options), source_number=num, opening=len(initial),
                              thread=thread, segment=segment, begin=step-turns+1, end=step,
                              extras=list(map(len, inc)), caps=caps, visible=visible,
                              bound=len(initial)+sum(caps)+sum(map(len, inc))+3*turns)))
        data = dict(pool=pool, initial=initial, inc=inc, caps=caps, visible=visible, separator=encode("<|im_end|>\n"))
        if history:
            data["opening_addition"] = len(window[0]["new"])
            data["history"] = [prefix[a["pos"]:b["pos"]] for a, b in zip(window, window[1:])]
            assert all(row["pos"] + len(row["new"]) + row["cap"] < pool for row in window)
        yield target, data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path.home() / ".local/share/opencode/opencode.db")
    p.add_argument("--source", type=Path, action="append")
    p.add_argument("--cutoff", type=int)
    p.add_argument("--model", type=Path, default=Path("build/tokenizer"))
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--history", action="store_true", help="restore recorded assistant messages before each next prompt")
    p.add_argument("--target", nargs=2, type=int, action="append", metavar=("START", "POOL"),
                   help="desired opening length and fixed KV pool, repeat for multiple lengths")
    p.add_argument("--output", type=Path, help="private directory outside git tracking")
    args = p.parse_args()
    os.umask(0o077)
    db = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("BEGIN")
    cutoff = args.cutoff or db.execute("SELECT max(time_created) FROM session_message").fetchone()[0]
    rows = profile(db, cutoff)
    if args.source:
        targets = dict(args.target) if args.target else {65536: 81920, 118784: 139264, 178176: 196608, 245760: 262144, 393216: 425984}
        medians = [stats.median(row[i] for row in rows) for i in (2, 4, 3)]
        stem = "history" if args.history else "session"
        for n, data in collect(db, cutoff, args.source, args.model, args.turns, targets, medians, args.history):
            if args.output:
                with (args.output / f"{stem}-{n}.json").open("x") as f:
                    json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
