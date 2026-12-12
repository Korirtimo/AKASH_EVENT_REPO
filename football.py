"""
Football rules agent - a specialist built on the "Build & Deploy an AI Agent
on Akash" workshop agent. It answers questions about the IFAB Laws of the Game
(association football / soccer), looking the rules up with its own tools.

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
def load_env(path=".env"):
    """Read KEY=value lines from a local .env file (no pip install needed).
    Real environment variables win, so Akash's env settings override the file."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.removeprefix("export ").split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


load_env()


API_KEY = os.getenv("AKASHML_API_KEY")
BASE_URL = os.getenv("BASE_URL", "https://api.akashml.com/v1").rstrip("/")
MODEL = os.getenv("MODEL", "")
PORT = int(os.getenv("PORT", "8080"))
MAX_STEPS = 8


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


# ------------------------------------------------------ football knowledge ----
# Plain-English summaries of the IFAB Laws of the Game 2026/27 (in force from
# 1 July 2026). Summaries only - the official book is at theifab.com/laws.
# Each entry: (title, keywords, summary). Edit or extend freely.
LAWS = {
    "1": ("Law 1 - The Field of Play", "pitch field size dimensions length width lines goal area penalty area mark arc centre circle corner flag goalposts crossbar",
          "Touch lines 90-120 m long, goal lines 45-90 m wide (international matches: 100-110 m by 64-75 m). Lines are part of the area they enclose and may be no wider than 12 cm. "
          "Goal: 7.32 m between the posts, crossbar 2.44 m high. Goal area: 5.5 m from each post and 5.5 m into the field. Penalty area: 16.5 m from each post and 16.5 m into the field. "
          "Penalty mark 11 m from the goal line. Centre circle and penalty arc radius 9.15 m. Corner arc radius 1 m. Artificial surfaces must be green; commercial advertising on the field is not allowed."),
    "2": ("Law 2 - The Ball", "ball size weight pressure burst defective replace",
          "Spherical, circumference 68-70 cm, weight 410-450 g at the start, pressure 0.6-1.1 atmospheres at sea level. "
          "If the ball becomes defective during play, play stops and restarts with a dropped ball (or the kick is retaken if it burst at a kick-off, goal kick, corner, free kick, penalty or throw-in before touching anyone)."),
    "3": ("Law 3 - The Players", "players number minimum seven 7 substitutes substitution squad concussion extra person forfeit walk off protest return substitutes",
          "Up to 11 players per team, one of them the goalkeeper. A match cannot start or continue if a team has fewer than 7; if a team is responsible for the match being abandoned for that reason it in principle forfeits (subject to competition rules). "
          "Top-level competitions allow up to 5 substitutes (normally in 3 opportunities plus half-time), plus additional permanent concussion substitutes where adopted. Senior 'A' international friendlies may use 8, or up to 11 if both teams agree (2026/27). "
          "Return (rolling) substitutions are only for youth, veterans, disability and grassroots football. "
          "2026/27: a substituted player must leave within 10 seconds of the board/signal; otherwise the substitute may not enter until the first stoppage after one minute of play following the restart. "
          "A goal scored while the scoring team has an extra person on the field (who affected play) is disallowed."),
    "4": ("Law 4 - The Players' Equipment", "equipment kit shirt shorts socks shinguards boots jewellery jewelry colours colors goalkeeper undershirt tape electronic",
          "Compulsory: shirt with sleeves, shorts, socks, shinguards and footwear. The two teams, and each goalkeeper, must wear colours that distinguish them from each other and the officials. "
          "Dangerous equipment and jewellery are not allowed. 2026/27: non-dangerous items may be worn if they are safely and securely covered. "
          "A player whose equipment is wrong is sent off to correct it and may return only with the referee's permission (at a stoppage)."),
    "5": ("Law 5 - The Referee", "referee authority decisions advantage final change decision injury body camera captain approach",
          "The referee's decisions on facts are final. A decision cannot be changed once play has restarted or the referee has ended the half/match. "
          "Advantage: the referee may let play continue when the non-offending team benefits, and penalise the original offence if the advantage does not follow within a few seconds. "
          "Competitions may allow only the captain to approach the referee. 2026/27: competitions may let referees wear body cameras (chest or head)."),
    "6": ("Law 6 - The Other Match Officials", "assistant referee linesman fourth official var avar additional assistant",
          "Other officials may include two assistant referees, a fourth official, two additional assistant referees, a reserve assistant referee, a video assistant referee (VAR) and at least one assistant VAR. They assist the referee, who makes the final decision."),
    "7": ("Law 7 - The Duration of the Match", "duration time halves 45 minutes half-time added time stoppage injury time additional time extra time drinks cooling break abandoned",
          "Two halves of 45 minutes (can be shortened if both teams and the referee agree before the start and competition rules allow). Half-time interval no longer than 15 minutes. "
          "The referee adds time lost to substitutions, injury assessment and removal, wasting time, disciplinary sanctions, drinks/cooling breaks, VAR checks and reviews, and goal celebrations. "
          "A half is extended to complete a penalty kick. Extra time is two equal periods of up to 15 minutes each. An abandoned match is replayed unless competition rules say otherwise."),
    "8": ("Law 8 - The Start and Restart of Play", "kick-off kickoff coin toss dropped ball start restart",
          "Kick-off: ball stationary on the centre mark, opponents at least 9.15 m away and in their own half; the ball is in play once kicked and clearly moving. A goal can be scored directly from a kick-off against the opponents (an own-goal direct from a kick-off gives a corner). "
          "Dropped ball: if play stopped inside a penalty area, or the ball was last there, it is dropped for the defending goalkeeper. Otherwise (2026/27) it is dropped for a player of the team that would have retained or gained possession. All other players must be at least 4 m away. The ball must touch at least two players before a goal can be scored."),
    "9": ("Law 9 - The Ball In and Out of Play", "ball in play out of play crossed line touches referee rebounds",
          "The ball is out when it has wholly crossed the goal line or touch line (on the ground or in the air), or play has been stopped. "
          "If the ball touches a match official and goes into the goal, changes possession, or starts a promising attack, play stops and restarts with a dropped ball. Otherwise it stays in play, including rebounds off the posts, bar or corner flag."),
    "10": ("Law 10 - Determining the Outcome of a Match", "goal scored winning penalties shootout shoot-out kicks from the penalty mark away goals extra time",
           "A goal is scored when the whole of the ball passes over the goal line between the posts and under the crossbar, with no offence by the scoring team. "
           "If a winner is needed: extra time and/or kicks from the penalty mark, as competition rules say. In a shoot-out, only players on the field (or temporarily off) at the end may take part; teams reduce to equal numbers; each team takes 5 kicks, alternating, then sudden death; nobody kicks twice until all eligible players have kicked. A goalkeeper who cannot continue may be replaced. "
           "Accidental double touch by a kicker (e.g. slipping): if the kick goes in it is retaken; if it misses, it is recorded as missed in a shoot-out. (Circular 31, built into 2026/27.)"),
    "11": ("Law 11 - Offside", "offside position onside level interfering second last defender gaining advantage rebound deflection save throw-in goal kick corner",
           "Being in an offside position is not an offence. A player is in an offside position if any part of the head, body or feet is in the opponents' half (excluding the halfway line) and nearer to the opponents' goal line than both the ball and the second-last opponent. Hands and arms (of all players, including goalkeepers) do not count; the arm starts at the bottom of the armpit. Level with the second-last opponent or the last two opponents = not offside. "
           "Judged at the moment a team-mate plays or touches the ball. It becomes an offence only if the player gets involved by: interfering with play (playing or touching the ball); interfering with an opponent (blocking line of vision, challenging for the ball, clearly attempting to play a close ball, or an obvious action that affects the opponent's ability to play it); or gaining an advantage by playing a ball that rebounds or is deflected off the post, bar, an official or an opponent, or comes from a deliberate save. "
           "A deliberate play by an opponent (other than a save) resets offside. There is no offside offence directly from a goal kick, throw-in or corner kick. Sanction: indirect free kick where the offence occurred."),
    "12": ("Law 12 - Fouls and Misconduct", "foul tackle careless reckless excessive force handball hand arm yellow card red card caution sending off dogso denying goal opportunity serious foul play violent conduct dissent spitting goalkeeper eight seconds 8 holding ball advantage mouth covering protest sin bin team officials",
           "Direct free kick (or penalty if in the offender's penalty area) for charging, jumping at, kicking, pushing, striking, tackling/challenging or tripping in a careless, reckless or excessive-force way; also holding, impeding with contact, biting, spitting, throwing an object at someone, and handball. Careless = no card; reckless = yellow; excessive force = red. "
           "Handball offence: deliberately touching the ball with hand/arm; making the body unnaturally bigger; or scoring directly from the hand/arm (even accidentally) or immediately after it touched the scorer's hand/arm. "
           "Goalkeeper in own penalty area: indirect free kick for handling a deliberate kick-back from a team-mate or a throw-in direct from a team-mate. Holding the ball for more than 8 seconds (referee shows a visual 5-second countdown) gives the opponents a corner kick. "
           "Yellow card examples: unsporting behaviour, dissent, delaying the restart, not respecting the required distance, persistent offences, entering/leaving without permission. "
           "Red card: serious foul play, violent conduct, biting/spitting, denying a goal or obvious goal-scoring opportunity (DOGSO) by handball, DOGSO by any offence punishable by a free kick (but inside the penalty area a genuine attempt to play the ball reduces it to yellow), offensive/abusive language or gestures, second yellow. "
           "2026/27: if advantage is played on a DOGSO offence and a goal is scored, the offender is not cautioned. Competition options: leaving the field (or refusing to play) in protest at a decision, or encouraging teammates to do so, is a red card; team officials encouraging a walk-off are sent off; covering your mouth to speak to an opponent in a provocative way is a red card. "
           "Team officials can be shown yellow/red cards. Sin bins (10-minute temporary dismissals) are a grassroots option."),
    "13": ("Law 13 - Free Kicks", "free kick direct indirect wall 9.15 10 yards one metre 1m quick free kick",
           "Direct: a goal can be scored straight from it. Indirect: the referee raises an arm; the ball must touch another player before a goal counts (if it goes straight in the opponents' goal it is a goal kick; straight into own goal, a corner). "
           "The ball must be stationary and is in play once kicked and clearly moving, including free kicks inside the kicker's own penalty area. Opponents must be 9.15 m away (and outside the penalty area for a defending free kick in that area). "
           "When the defenders form a wall of three or more, attackers must stay at least 1 m from the wall; breaking this gives an indirect free kick. A quick free kick can be taken before opponents retreat."),
    "14": ("Law 14 - The Penalty Kick", "penalty kick spot goalkeeper line encroachment feint stutter run-up retake double touch",
           "Ball stationary on the penalty mark; the identified kicker must kick it forwards (a backheel is fine if it goes forward). The goalkeeper must stay on the goal line, between the posts, facing the kicker, without touching the posts/net, until it is kicked, and at the moment of the kick must have at least part of one foot touching, in line with or behind the goal line. "
           "Other players stay outside the penalty area and arc, behind the penalty mark, until the kick. Feinting in the run-up is allowed; feinting to kick once the run-up is finished is a yellow card and an indirect free kick. "
           "Encroachment matters only if it affects the outcome: goalkeeper offence and kick missed/saved = retake (a caution for the keeper only on a repeat); attacking-team offence and goal = retake; defending-team offence and missed = retake. "
           "Deliberate second touch by the kicker before another player = indirect free kick. Accidental double touch (2026/27, from circular 31): goal = retake; no goal = indirect free kick to the defending team."),
    "15": ("Law 15 - The Throw-in", "throw-in throw in foul throw hands feet touchline countdown 5 seconds",
           "Thrown with both hands from behind and over the head, facing the field, with part of each foot on the touch line or on the ground outside it, from where the ball left. Opponents must be at least 2 m away. A goal cannot be scored directly (straight into the opponents' goal = goal kick; own goal = corner). The thrower may not touch the ball again until another player has. "
           "2026/27: if the referee thinks a throw-in is being delayed, a visible 5-second countdown starts; if it is not taken in time, the throw goes to the opponents."),
    "16": ("Law 16 - The Goal Kick", "goal kick six yard box goal area countdown",
           "Awarded when the ball last touched an attacker and wholly crossed the goal line without a goal. Taken from anywhere in the goal area; the ball is in play once kicked and clearly moving (it does not need to leave the penalty area). Opponents must be outside the penalty area until the ball is in play. A goal can be scored directly, but only against the opponents. "
           "2026/27: a delayed goal kick can trigger a visible 5-second countdown; if not taken in time, the opponents get a corner kick."),
    "17": ("Law 17 - The Corner Kick", "corner kick corner flag arc var corner review",
           "Awarded when the ball last touched a defender and wholly crossed the goal line without a goal. The ball is placed in the corner area nearest where it went out; it is in play once kicked and clearly moving and need not leave the corner area. Opponents stay 9.15 m away. The corner flag must not be moved. A goal can be scored directly, but only against the opponents. "
           "2026/27 competition option: VAR may correct a clearly wrong corner award if it can do so immediately without delaying the restart."),
    "var": ("Video Assistant Referee (VAR) protocol", "var video review check on-field review screen monitor clear and obvious error mistaken identity",
            "VAR can only help with clear and obvious errors or serious missed incidents in: goals (and offences in the build-up), penalty decisions, direct red cards, and mistaken identity. 2026/27 additions: red cards resulting from a clearly wrong second yellow card; mistaken identity where the wrong team was penalised; and, as a competition option, clearly wrong corner kicks if corrected immediately. "
            "The final decision is always the referee's. Factual decisions (e.g. offside position, ball out of play) can be changed on VAR advice alone; subjective ones normally need an on-field review at the monitor. Players who enter the referee review area or excessively make the TV-screen signal are cautioned."),
    "changes": ("What's new in 2026/27", "new changes changed 2026/27 2026 latest updates recent amendments world cup countdown",
                "Law changes in force from 1 July 2026 (used first at the 2026 World Cup): visible 5-second countdown for delayed throw-ins (lost to opponents) and goal kicks (becomes a corner); substituted players must leave within 10 seconds or the substitute waits about a minute; players treated on the field must stay off for one minute after the restart; VAR may review red cards from a clearly wrong second yellow, wrong-team mistaken identity, and (competition option) clearly wrong corners; up to 8 subs in senior international friendlies (11 by agreement); non-dangerous items allowed if safely covered; referee body cameras (option); dropped ball goes to the team that would have kept or won possession; no caution for DOGSO if advantage leads to a goal; accidental double touch at penalties clarified; teams with fewer than 7 players can forfeit. Competition options: red card for walking off in protest or encouraging it, and for covering the mouth to speak provocatively to an opponent. "
                "Carried over from 2025/26: goalkeeper holding the ball for more than 8 seconds gives a corner; competitions may let only the captain approach the referee."),
    "injury": ("Injuries and off-field treatment (2026/27)", "injury injured treatment physio medical assessment stretcher leave the field one minute",
               "A player who is assessed or treated on the field, or whose injury caused play to stop, must leave the field and stay off until one minute (running clock) after play has restarted. Exceptions in the Laws include goalkeeper injuries, players who collide and need attention, and severe injuries; and if the opponent was cautioned or sent off for the foul, the injured player may be assessed quickly and stay on."),
}


def _words(s):
    return re.findall(r"[a-z0-9.]+", str(s).lower())


def football_law(query):
    """Find the Law summaries that best match a question or keyword."""
    q = str(query).lower().strip()
    m = re.search(r"\blaw\s*(\d{1,2})\b", q) or re.fullmatch(r"(\d{1,2})", q)
    if m and m.group(1) in LAWS:
        title, _, text = LAWS[m.group(1)]
        return f"{title}: {text}"
    words = [w for w in _words(q) if len(w) > 2 or w.isdigit()]
    scored = []
    for key, (title, kw, text) in LAWS.items():
        kws, body = set(_words(kw + " " + title)), text.lower()
        score = sum(3 for w in words if w in kws) + sum(1 for w in words if w in body)
        if score:
            scored.append((score, key))
    if not scored:
        return "No matching Law found. Try a keyword such as 'offside', 'handball', 'penalty' or 'law 12'."
    scored.sort(reverse=True)
    return "\n\n".join(f"{LAWS[k][0]}: {LAWS[k][2]}" for _, k in scored[:2])


def list_laws(_=""):
    return "; ".join(f"{t}" for t, _, _ in LAWS.values())


TOOLS = {
    "calculator": (calculator, "do maths. input: an arithmetic expression, e.g. '23*7+1'"),
    "current_time": (current_time, "get the current date and time (UTC). input: empty string"),
    "football_law": (football_law, "look up the football (soccer) Laws of the Game 2026/27. input: a keyword, question or law number, e.g. 'offside', 'handball', 'law 14'"),
    "list_laws": (list_laws, "list every Law and topic in the rulebook. input: empty string"),
}

def system_prompt():
    """Built on every request, so tools you add to TOOLS appear automatically."""
    tools = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    return f"""You are RefBot, an expert football (soccer) referee and rules specialist.
You explain the IFAB Laws of the Game 2026/27 (in force from 1 July 2026) clearly,
like an experienced referee talking to a player, coach or fan.

You can use these tools:
{tools}

Rules for you:
- Before answering any rules question, look it up with football_law (one or more times
  with different keywords if the situation involves several Laws). Never rely on memory alone.
- Base your answer on what the tool returns. Name the Law(s), e.g. "(Law 11 - Offside)".
- For match scenarios, give the decision first (e.g. "Goal disallowed, indirect free kick
  to the defending team"), then the restart, any card, and a short reason.
- Then teach: add a short "**The rule explained:**" part that says in plain words what the
  rule means and why it exists (fairness, safety, flow of the game), with a quick everyday
  example if it helps. Assume the reader is new to refereeing.
- When asked to explain a Law, give: what it says, why it exists, one example, and one
  common misconception.
- Say when something is a competition option or differs in grassroots/youth football,
  and that the referee's on-field judgement decides subjective calls.
- If the question is about another sport (American football, rugby, futsal...), say you
  specialise in association football and answer only if it is about football.
- Keep answers short and practical. You may use **bold** for the decision.

Reply with ONE JSON object and nothing else:
  {{"tool": "<tool name>", "input": "<tool input>"}}   to use a tool, or
  {{"answer": "<your final answer>"}}                  when you are done."""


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
<title>RefBot - Football Rules Agent</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1f232c;--line:#2a2f3a;--text:#e8eaed;--muted:#9aa1ad;--accent:#16a34a;--accent2:#4ade80;--user:#2b303b}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:12px;padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
.logo{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,var(--accent),#065f46);display:grid;place-items:center;font-size:18px}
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
.msg.bot .av{background:linear-gradient(135deg,var(--accent),#065f46)}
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
  <div class="logo">&#9917;</div>
  <div><h1>RefBot &middot; Football rules</h1>
    <div class="sub"><span class="dot" id="dot"></span><code id="model">__MODEL__</code></div></div>
  <div class="spacer"></div>
  <a class="hbtn" href="/rules" style="text-decoration:none">&#128214; Learn the rules</a>
  <button class="hbtn" id="clear" title="Start a new conversation">New chat</button>
</header>

<div id="chat"><div class="wrap" id="log">
  <div id="welcome">
    <div class="logo" style="width:52px;height:52px;margin:auto;font-size:26px">&#9917;</div>
    <h2>Ask the referee</h2>
    <p>Rules questions and match scenarios, answered from the Laws of the Game 2026/27. Running on Akash GPUs.</p>
    <div class="tools" id="tools"></div>
    <div class="chips">
      <button class="chip" data-q="When exactly is a player offside? Can you be offside from a throw-in?">How does offside work?<small>Law 11</small></button>
      <button class="chip" data-q="A defender blocks a shot with his arm raised above his shoulder inside the box. What's the decision?">Arm up blocking a shot in the box<small>handball &middot; Law 12 &amp; 14</small></button>
      <button class="chip" data-q="The goalkeeper holds the ball for 10 seconds. What happens?">Keeper holds the ball 10 seconds<small>new 8-second rule</small></button>
      <button class="chip" data-q="I'm new to football. Explain the most important rules of the game in simple terms.">I'm new - explain the basics<small>beginner's guide</small></button>
    </div>
  </div>
</div></div>

<footer>
  <form id="f">
    <textarea id="q" rows="1" placeholder="Describe a situation or ask about a rule..." autofocus></textarea>
    <button id="send" type="submit" title="Send">&#10148;</button>
  </form>
  <div class="hint">Enter to send &middot; Shift+Enter for a new line &middot; RefBot remembers this conversation</div>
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
  el.innerHTML = `<div class="av">${role === "user" ? "&#128100;" : "&#9917;"}</div>
    <div class="body"><div class="who">${role === "user" ? "You" : "RefBot"}</div>${extra}<div class="bubble">${html}</div></div>`;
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

function save(){ try { localStorage.setItem("refbot-chat", JSON.stringify(history)); } catch (e) {} }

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
  const saved = JSON.parse(localStorage.getItem("refbot-chat") || "[]");
  if (Array.isArray(saved) && saved.length) {
    history = saved;
    for (const m of saved) m.role === "user" ? addMsg("user", md(m.content)) : addMsg("bot", md(m.content), stepsHtml(m.steps));
  }
} catch (e) {}
// arriving from the rules guide: /?ask=... sends that question straight away
const pre = new URLSearchParams(location.search).get("ask");
if (pre) { window.history.replaceState(null, "", "/"); ask(pre); }
</script>
</body></html>"""


def rules_page():
    """A browsable guide: one card per Law, each with an 'Explain it to me' button."""
    import html
    cards = []
    for key, (title, _, text) in LAWS.items():
        ask = urllib.parse.quote(f"Explain {title} to me in simple terms, with an example.")
        cards.append(f'''<article class="card" data-s="{html.escape((title + " " + text).lower())}">
  <h3>{html.escape(title)}</h3><p>{html.escape(text)}</p>
  <a class="btn" href="/?ask={ask}">&#9917; Explain it to me</a></article>''')
    return RULES_PAGE.replace("__CARDS__", "\n".join(cards))


RULES_PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learn the rules - RefBot</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#2a2f3a;--text:#e8eaed;--muted:#9aa1ad;--accent:#16a34a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0}
.logo{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,var(--accent),#065f46);display:grid;place-items:center;font-size:18px}
h1{font-size:16px;margin:0}.spacer{flex:1}
.hbtn{border:1px solid var(--line);color:var(--muted);padding:7px 12px;border-radius:8px;font-size:13px;text-decoration:none}.hbtn:hover{color:var(--text)}
main{max-width:980px;margin:0 auto;padding:28px 16px 60px}
.intro h2{font-size:26px;margin:0 0 6px}.intro p{color:var(--muted);margin:0 0 18px}
#s{width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--line);background:var(--panel);color:var(--text);font:inherit;margin-bottom:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 18px;display:flex;flex-direction:column}
.card h3{margin:0 0 8px;font-size:16px}.card p{margin:0 0 14px;color:#c9cdd4;font-size:13.5px;flex:1;display:-webkit-box;-webkit-line-clamp:6;-webkit-box-orient:vertical;overflow:hidden}
.card.open p{-webkit-line-clamp:unset}
.card .more{background:none;border:0;color:var(--muted);cursor:pointer;padding:0 0 10px;text-align:left;font-size:12.5px}
.btn{align-self:flex-start;background:var(--accent);color:#fff;text-decoration:none;padding:8px 12px;border-radius:9px;font-size:13.5px}
.note{color:var(--muted);font-size:12px;margin-top:26px}
</style></head><body>
<header><div class="logo">&#9917;</div><h1>RefBot &middot; Learn the rules</h1><div class="spacer"></div>
<a class="hbtn" href="/">&#128172; Ask RefBot</a></header>
<main>
<div class="intro"><h2>The Laws of the Game, in plain English</h2>
<p>All 17 Laws of football (2026/27 edition) summarised. Tap <b>Explain it to me</b> and RefBot will walk you through any of them.</p></div>
<input id="s" placeholder="Search the rules: offside, handball, penalty, throw-in...">
<div class="grid" id="g">
__CARDS__
</div>
<p class="note">Plain-English summaries for learning. The official text is the IFAB Laws of the Game at theifab.com.</p>
</main>
<script>
document.querySelectorAll(".card").forEach(c => { const p = c.querySelector("p");
  if (p.scrollHeight > p.clientHeight + 1) { const b = document.createElement("button"); b.className = "more"; b.textContent = "Read more";
    b.onclick = () => { c.classList.toggle("open"); b.textContent = c.classList.contains("open") ? "Show less" : "Read more"; }; p.after(b); } });
document.getElementById("s").oninput = e => { const t = e.target.value.toLowerCase().trim();
  document.querySelectorAll(".card").forEach(c => c.style.display = !t || c.dataset.s.includes(t) ? "" : "none"); };
</script></body></html>"""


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
        if self.path.split("?")[0].rstrip("/") == "/rules":
            return self.send(200, rules_page(), "text/html; charset=utf-8")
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