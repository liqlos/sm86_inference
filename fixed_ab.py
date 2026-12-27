"""Fixed-prompt check on the same attachment, independent of OpenCode session metadata."""
import hashlib
import json
from pathlib import Path
import urllib.request
import time

body = json.dumps(dict(model="local", temperature=0, max_tokens=1536, seed=13,
    messages=[dict(role="user", content=Path("build/opencode-ab/context.txt").read_text())])).encode()
request = urllib.request.Request("http://127.0.0.1:18472/v1/chat/completions", body, {"Content-Type": "application/json"})
t = time.monotonic()
with urllib.request.urlopen(request, timeout=160) as r:
    data = json.load(r)
msg = data["choices"][0]["message"]
print(json.dumps(dict(elapsed=time.monotonic()-t, usage=data["usage"], request=hashlib.sha256(body).hexdigest(),
    answer=hashlib.sha256(json.dumps([msg.get("reasoning_content"),msg.get("content")]).encode()).hexdigest())))
