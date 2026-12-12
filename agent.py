"""
Tiny AI agent for the "Build & Deploy an AI Agent on Akash" workshop.

An agent = an LLM in a loop that can call tools.
  1. We send the question + a list of tools to the model.
  2. The model replies with JSON: either {"tool": ..., "input": ...} or {"answer": ...}.
  3. If it asked for a tool, we run it, give the result back, and loop.

Python standard library only -> no pip install, no Docker build needed.
The LLM runs on AkashML (OpenAI-compatible inference on Akash GPUs).

Env vars:
  AKASHML_API_KEY  (required)  your key from akashml.com
  MODEL            (optional)  model id; if empty we pick one from /v1/models
  BASE_URL         (optional)  default https://api.akashml.com/v1
  PORT             (optional)  default 8080
"""
import ast, datetime, json, operator, os, re, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
try:  # optional: reads a local .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


API_KEY = os.getenv("AKASHML_API_KEY")
BASE_URL = os.getenv("BASE_URL", "https://api.akashml.com/v1").rstrip("/")
MODEL = os.getenv("MODEL", "")
PORT = int(os.getenv("PORT", "8080"))
MAX_STEPS = 6


# ---------------------------------------------------------------- tools ----
def calculator(expr):
    """Safely evaluate arithmetic like '(12.5 * 4) / 3'."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
           ast.USub: operator.neg}

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ** % allowed")

    return str(ev(ast.parse(str(expr), mode="eval").body))


def current_time(_=""):
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def weather(city):
    """Live weather from open-meteo.com (free, no key)."""
    q = urllib.parse.quote(str(city))
    geo = http_json(f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1")
    if not geo.get("results"):
        return f"city not found: {city}"
    p = geo["results"][0]
    w = http_json("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
                  "&current=temperature_2m,wind_speed_10m" % (p["latitude"], p["longitude"]))
    c = w["current"]
    return f"{p['name']}, {p.get('country', '')}: {c['temperature_2m']}°C, wind {c['wind_speed_10m']} km/h"


TOOLS = {
    "calculator": (calculator, "do maths. input: an arithmetic expression, e.g. '23*7+1'"),
    "current_time": (current_time, "get the current date and time (UTC). input: empty string"),
    "weather": (weather, "get the live weather for a city. input: city name, e.g. 'London'"),
}

def system_prompt():
    """Built on every request, so tools you add to TOOLS appear automatically."""
    tools = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    return f"""You are a helpful agent. You can use these tools:
{tools}

Reply with ONE JSON object and nothing else:
  {{"tool": "<tool name>", "input": "<tool input>"}}   to use a tool, or
  {{"answer": "<your final answer>"}}                  when you are done.
Use a tool whenever it helps (always use calculator for maths)."""


# ------------------------------------------------------------------ LLM ----
def http_json(url, body=None, headers=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json", "User-Agent": "akash-workshop-agent", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def auth():
    return {"Authorization": f"Bearer {API_KEY}"}


def pick_model():
    """Use MODEL if set, otherwise choose a small, cheap model from the provider's list."""
    if MODEL:
        return MODEL
    ids = [m["id"] for m in http_json(f"{BASE_URL}/models", headers=auth()).get("data", [])]
    for hint in ("gpt-oss-20b", "gpt-oss", "qwen", "llama"):
        for i in ids:
            if hint in i.lower():
                return i
    return ids[0]


def chat(messages):
    r = http_json(f"{BASE_URL}/chat/completions", {
        "model": ACTIVE_MODEL, "messages": messages, "temperature": 0}, headers=auth())
    return r["choices"][0]["message"].get("content") or ""


def parse_json(text):
    """Models sometimes wrap JSON in prose or ```fences``` - grab the first {...}."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {"answer": text.strip()}
    except json.JSONDecodeError:
        return {"answer": text.strip()}


# ---------------------------------------------------------- agent loop ----
MAX_HISTORY = 20  # earlier chat turns sent back to the model


def clean_history(history):
    """Keep only well-formed user/assistant turns sent by the browser."""
    out = []
    for m in (history or [])[-MAX_HISTORY:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            text = str(m.get("content", ""))[:2000]
            if m["role"] == "assistant":  # keep the JSON format the model expects
                text = json.dumps({"answer": text})
            out.append({"role": m["role"], "content": text})
    return out


def run_agent(question, history=None):
    messages = [{"role": "system", "content": system_prompt()},
                *clean_history(history),
                {"role": "user", "content": question}]
    steps = []
    for _ in range(MAX_STEPS):
        reply = chat(messages)
        action = parse_json(reply)
        messages.append({"role": "assistant", "content": reply})
        if "answer" in action:
            return {"answer": str(action["answer"]), "steps": steps}
        name, arg = action.get("tool"), action.get("input", "")
        try:
            result = TOOLS[name][0](arg) if name in TOOLS else f"unknown tool: {name}"
        except Exception as e:  # show errors to the model so it can recover
            result = f"error: {e}"
        steps.append({"tool": name, "input": arg, "result": result})
        messages.append({"role": "user", "content": f"Tool result: {result}"})
    return {"answer": "Stopped: too many steps.", "steps": steps}


# ------------------------------------------------------------ web page ----
# A ChatGPT-style chat UI. The browser keeps the conversation and sends it with
# each question, so the server stays stateless (easy to scale on Akash).
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Akash Agent Chat</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1f232c;--line:#2a2f3a;--text:#e8eaed;--muted:#9aa1ad;--accent:#ff414c;--accent2:#ff6b73;--user:#2b303b}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:12px;padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
.logo{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,var(--accent),#c2185b);display:grid;place-items:center;font-size:18px}
header h1{font-size:16px;margin:0;font-weight:600}
.sub{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px}
.dot{width:7px;height:7px;border-radius:50%;background:#3ddc84}
.dot.off{background:#f4b400}
header .spacer{flex:1}
.hbtn{background:transparent;border:1px solid var(--line);color:var(--muted);padding:7px 12px;border-radius:8px;cursor:pointer;font-size:13px}
.hbtn:hover{color:var(--text);border-color:var(--muted)}
#chat{flex:1;overflow-y:auto;padding:24px 16px 8px}
.wrap{max-width:780px;margin:0 auto}
.msg{display:flex;gap:12px;margin:0 0 20px;animation:in .2s ease}
@keyframes in{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.av{flex:0 0 30px;height:30px;border-radius:8px;display:grid;place-items:center;font-size:15px;background:var(--panel2)}
.msg.bot .av{background:linear-gradient(135deg,var(--accent),#c2185b)}
.body{min-width:0;flex:1}
.who{font-size:12px;color:var(--muted);margin-bottom:3px}
.bubble{white-space:normal;word-wrap:break-word}
.msg.user .bubble{background:var(--user);padding:10px 14px;border-radius:12px;display:inline-block;max-width:100%}
.bubble code{background:var(--panel2);padding:1px 5px;border-radius:4px;font:13px ui-monospace,Menlo,monospace}
.bubble pre{background:var(--panel2);padding:10px 12px;border-radius:8px;overflow-x:auto}
.bubble pre code{background:none;padding:0}
.bubble.err{color:#ff8a8a}
.steps{margin:2px 0 8px;border:1px solid var(--line);border-radius:10px;background:var(--panel);font-size:13px}
.steps summary{cursor:pointer;padding:7px 12px;color:var(--muted);list-style:none;user-select:none}
.steps summary::-webkit-details-marker{display:none}
.steps summary:before{content:"\25B8  "}
.steps[open] summary:before{content:"\25BE  "}
.step{padding:8px 12px;border-top:1px solid var(--line);font:12.5px ui-monospace,Menlo,monospace}
.step .t{color:var(--accent2)}
.step .r{color:var(--muted);margin-top:3px;white-space:pre-wrap}
.typing span{display:inline-block;width:7px;height:7px;margin-right:4px;border-radius:50%;background:var(--muted);animation:b 1.2s infinite}
.typing span:nth-child(2){animation-delay:.15s}.typing span:nth-child(3){animation-delay:.3s}
@keyframes b{0%,80%,100%{opacity:.25;transform:translateY(0)}40%{opacity:1;transform:translateY(-3px)}}
.meta{font-size:11.5px;color:var(--muted);margin-top:4px;display:flex;gap:10px}
.meta button{background:none;border:0;color:var(--muted);cursor:pointer;padding:0;font-size:11.5px}
.meta button:hover{color:var(--text)}
#welcome{text-align:center;padding:40px 10px 10px}
#welcome h2{margin:12px 0 4px;font-size:24px}
#welcome p{color:var(--muted);margin:0 0 22px}
.tools{display:flex;flex-wrap:wrap;justify-content:center;gap:6px;margin-bottom:22px}
.tool{font-size:12px;border:1px solid var(--line);border-radius:999px;padding:3px 10px;color:var(--muted)}
.chips{display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:left;max-width:600px;margin:auto}
@media(max-width:520px){.chips{grid-template-columns:1fr}}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px;cursor:pointer;color:var(--text);font-size:14px;text-align:left}
.chip:hover{border-color:var(--accent)}
.chip small{display:block;color:var(--muted);font-size:12px;margin-top:2px}
footer{padding:10px 16px 16px;background:linear-gradient(transparent,var(--bg) 30%)}
form{max-width:780px;margin:0 auto;display:flex;align-items:flex-end;gap:8px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:8px 8px 8px 14px}
form:focus-within{border-color:var(--muted)}
textarea{flex:1;resize:none;border:0;outline:0;background:transparent;color:var(--text);font:inherit;max-height:180px;padding:6px 0}
#send{flex:0 0 38px;height:38px;border:0;border-radius:10px;background:var(--accent);color:#fff;font-size:18px;cursor:pointer}
#send:disabled{opacity:.4;cursor:default}
.hint{max-width:780px;margin:6px auto 0;font-size:11.5px;color:var(--muted);text-align:center}
</style></head>
<body>
<header>
  <div class="logo">&#129302;</div>
  <div><h1>My agent on Akash</h1>
    <div class="sub"><span class="dot" id="dot"></span><code id="model">__MODEL__</code></div></div>
  <div class="spacer"></div>
  <button class="hbtn" id="clear" title="Start a new conversation">New chat</button>
</header>

<div id="chat"><div class="wrap" id="log">
  <div id="welcome">
    <div class="logo" style="width:52px;height:52px;margin:auto;font-size:26px">&#129302;</div>
    <h2>What can I help with?</h2>
    <p>An LLM in a loop, running on Akash GPUs, with tools it can call.</p>
    <div class="tools" id="tools"></div>
    <div class="chips">
      <button class="chip" data-q="What's 17% of 2,340?">What's 17% of 2,340?<small>uses calculator</small></button>
      <button class="chip" data-q="What's the weather in Lagos right now?">Weather in Lagos?<small>uses weather</small></button>
      <button class="chip" data-q="What time is it in UTC, and what day of the week is it?">What time is it?<small>uses current_time</small></button>
      <button class="chip" data-q="Is it warmer in London or Nairobi right now, and by how many degrees?">London vs Nairobi?<small>chains several tools</small></button>
    </div>
  </div>
</div></div>

<footer>
  <form id="f">
    <textarea id="q" rows="1" placeholder="Message your agent..." autofocus></textarea>
    <button id="send" type="submit" title="Send">&#10148;</button>
  </form>
  <div class="hint">Enter to send &middot; Shift+Enter for a new line &middot; the agent remembers this conversation</div>
</footer>

<script>
const TOOLS = __TOOLS__;
const $ = id => document.getElementById(id);
const log = $("log"), chat = $("chat"), q = $("q"), sendBtn = $("send");
let history = [], busy = false;

const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
// tiny, safe markdown: escape first, then ```code```, `code`, **bold**, line breaks
function md(s){
  let h = esc(s);
  h = h.replace(/```(?:\w+)?\n?([\s\S]*?)```/g, (_, c) => "<pre><code>" + c + "</code></pre>");
  h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  return h.split(/(<pre>[\s\S]*?<\/pre>)/).map(p => p.startsWith("<pre>") ? p : p.replace(/\n/g, "<br>")).join("");
}
$("tools").innerHTML = TOOLS.map(t => `<span class="tool" title="${esc(t.desc)}">&#128295; ${esc(t.name)}</span>`).join("");

function scroll(){ chat.scrollTop = chat.scrollHeight; }

function addMsg(role, html, extra = ""){
  $("welcome")?.remove();
  const el = document.createElement("div");
  el.className = "msg " + (role === "user" ? "user" : "bot");
  el.innerHTML = `<div class="av">${role === "user" ? "&#128100;" : "&#129302;"}</div>
    <div class="body"><div class="who">${role === "user" ? "You" : "Agent"}</div>${extra}<div class="bubble">${html}</div></div>`;
  log.appendChild(el); scroll(); return el;
}

function stepsHtml(steps){
  if (!steps || !steps.length) return "";
  const rows = steps.map(s => `<div class="step"><span class="t">${esc(s.tool)}</span>(${esc(s.input)})<div class="r">&rarr; ${esc(s.result)}</div></div>`).join("");
  return `<details class="steps"><summary>Used ${steps.length} tool call${steps.length > 1 ? "s" : ""}</summary>${rows}</details>`;
}

function renderBot(d, secs){
  const el = addMsg("bot", d.error ? esc(d.error) : md(d.answer), stepsHtml(d.steps));
  if (d.error) el.querySelector(".bubble").classList.add("err");
  const meta = document.createElement("div"); meta.className = "meta";
  meta.innerHTML = `<span>${secs}s</span><button>Copy</button>`;
  meta.querySelector("button").onclick = e => { navigator.clipboard?.writeText(d.answer || d.error || ""); e.target.textContent = "Copied"; };
  el.querySelector(".body").appendChild(meta);
}

function save(){ try { localStorage.setItem("akash-chat", JSON.stringify(history)); } catch (e) {} }

async function ask(text){
  text = text.trim(); if (!text || busy) return;
  busy = true; sendBtn.disabled = true; q.value = ""; grow();
  addMsg("user", md(text));
  const typing = addMsg("bot", '<span class="typing"><span></span><span></span><span></span></span>');
  const t0 = performance.now();
  let d;
  try {
    const r = await fetch("/ask", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: text, history: history.slice(-20).map(m => ({role: m.role, content: m.content}))})});
    d = await r.json();
    $("dot").className = "dot";
  } catch (e) {
    d = {error: "Could not reach the agent: " + e.message};
    $("dot").className = "dot off";
  }
  typing.remove();
  renderBot(d, ((performance.now() - t0) / 1000).toFixed(1));
  history.push({role: "user", content: text});
  if (!d.error) history.push({role: "assistant", content: d.answer, steps: d.steps});
  save();
  busy = false; sendBtn.disabled = false; q.focus();
}

function grow(){ q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 180) + "px"; }
q.addEventListener("input", grow);
q.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(q.value); } });
$("f").onsubmit = e => { e.preventDefault(); ask(q.value); };
document.querySelectorAll(".chip").forEach(c => c.onclick = () => ask(c.dataset.q));
$("clear").onclick = () => { history = []; save(); location.reload(); };

// restore the previous conversation after a page refresh
try {
  const saved = JSON.parse(localStorage.getItem("akash-chat") || "[]");
  if (Array.isArray(saved) && saved.length) {
    history = saved;
    for (const m of saved) m.role === "user" ? addMsg("user", md(m.content)) : addMsg("bot", md(m.content), stepsHtml(m.steps));
  }
} catch (e) {}
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self.send(200, "ok", "text/plain")
        tools = json.dumps([{"name": k, "desc": d} for k, (_, d) in TOOLS.items()])
        page = PAGE.replace("__MODEL__", ACTIVE_MODEL).replace("__TOOLS__", tools.replace("</", "<\\/"))
        self.send(200, page, "text/html; charset=utf-8")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            q = str(body.get("question", "")).strip()[:2000]
            out = run_agent(q, body.get("history")) if q else {"error": "empty question"}
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        self.send(200, json.dumps(out), "application/json")


if __name__ == "__main__":
    if not API_KEY:
        raise SystemExit("Set AKASHML_API_KEY")
    ACTIVE_MODEL = pick_model()
    print(f"Agent ready on :{PORT} using model {ACTIVE_MODEL}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()