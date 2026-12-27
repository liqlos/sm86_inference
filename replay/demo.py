"""Loopback chat and in-process paired replay on one allocated 3090."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Lock
from time import monotonic

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from app import Template
from session_replay import Engine, config, measure, require


def serve(args):
    base = Path(os.environ["MODEL"])
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    template = Template(base / "chat_template.jinja")
    eos = json.loads((base / "generation_config.json").read_bytes())["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos])
    html = Path(__file__).with_name("demo.html").read_bytes()
    os.environ["FLASH_KV_POOL_TOKENS"] = str(args.context)
    lock = Lock()
    engine = Engine(str(base), devices="0", max_t=args.context)
    settings = {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "context": engine.max_t,
                "build": Path(os.environ["QE_LIB"]).name, "arm": args.arm, "idle": args.idle}
    last_use = monotonic()

    def select(variant):
        params = config("stock" if variant == "stock" else args.arm, 1, 0)
        require(engine.lib.sm86_arm(params) == 0, "kernel selection")

    def run(request, send):
        messages = request["messages"]
        limit = request["limit"]
        mode = request["mode"]
        if (mode not in ("fast", "stock", "compare") or type(limit) is not int or not 1 <= limit <= 8192
                or not isinstance(messages, list) or len(messages) % 2 != 1):
            raise ValueError("Проверьте режим и длину ответа.")
        clean = []
        for i, m in enumerate(messages):
            role = "assistant" if i % 2 else "user"
            if m["role"] != role or not isinstance(m["content"], str):
                raise ValueError("Нарушен порядок реплик.")
            clean.append({"role": role, "content": m["content"]})
        ids = tokenizer.encode(template.render(clean, enable_thinking=False), add_special_tokens=False).ids
        if not ids or len(ids) + limit >= engine.max_t:
            raise ValueError(f"В запросе {len(ids)} токенов, для ответа нужно ещё {limit}. Окно {engine.max_t}.")
        paired = mode == "compare"
        modes = ["stock", "fast", "fast", "stock"] if paired else [mode]
        if paired:
            send(warmup=True)
            for variant in ("fast", "stock"):
                engine.reset()
                select(variant)
                measure(engine, ids[:4096], 4, stops, False, False, None)
        first = None
        passes = []
        for i, variant in enumerate(modes):
            if paired or len(clean) == 1:
                engine.reset()
            select(variant)
            send(stage=variant, run=i + 1, count=len(modes), prompt=len(ids))
            stream = DecodeStream(skip_special_tokens=True)
            sent = 0

            def progress(tokens, cached):
                nonlocal sent
                delta = stream.step(tokenizer, tokens[sent:])
                sent = len(tokens)
                send(chunk=delta or "", tokens=sent, cached=cached)

            result, hit, _, times = measure(engine, ids, limit, stops, False, False, None, None if paired else progress)
            if paired and hit:
                raise RuntimeError("cache not reset")
            if first is None:
                first = result
            elif first != result:
                send(error="Выходные токены различаются. Сравнение скорости отменено.")
                return
            rate = (len(result) - 1) * 1000 / times["decode_ms"] if len(result) > 1 else 0
            passes.append(dict(mode=variant, cached=hit, tps=rate, **times))
            send(finished=i + 1)
        send(answer=tokenizer.decode(first, skip_special_tokens=True), tokens=len(first),
             stop=first[-1] in stops, prompt=len(ids), passes=passes)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def begin(self, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
            self.end_headers()

        def do_GET(self):
            if self.path == "/":
                self.begin("text/html")
                self.wfile.write(html)
            elif self.path == "/info":
                self.begin("application/json")
                self.wfile.write(json.dumps(settings).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal last_use
            if (self.path != "/chat" or self.headers.get("Content-Type") != "application/json"
                    or self.headers.get("Origin") not in (None, f"http://127.0.0.1:{args.port}")):
                self.send_error(403)
                return
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 16 * 1024 * 1024:
                self.send_error(413)
                return
            raw = self.rfile.read(n)
            if not lock.acquire(blocking=False):
                self.send_error(409)
                return

            def send(**data):
                self.wfile.write((json.dumps(data, ensure_ascii=False) + "\n").encode())

            try:
                self.begin("application/x-ndjson")
                try:
                    run(json.loads(raw), send)
                except (KeyError, ValueError, TypeError) as e:
                    send(error=str(e) if type(e) is ValueError else "Не удалось разобрать запрос.")
                except RuntimeError:
                    send(error="Ошибка движка. Сравнение прервано.")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                last_use = monotonic()
                lock.release()

    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            print("sm86 loopback ready", json.dumps(settings), flush=True)
            server.timeout = 1
            while lock.locked() or monotonic() - last_use < args.idle:
                server.handle_request()
    finally:
        engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--port", type=int, default=18386)
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--idle", type=int, default=3600, help="seconds without a completed chat before releasing the GPU")
    serve(p.parse_args())
