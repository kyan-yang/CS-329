"""Blind pairwise reading.

  python blind.py build NAME left.json right.json LEFT_LABEL RIGHT_LABEL   # items matched by id; sides shuffled
  python blind.py serve NAME [PORT]                                        # page shows request + Text A / Text B only
  python blind.py report NAME                                              # unblind: wins per label + exact binomial CI

The browser never receives the labels. Votes append to out/NAME_votes.jsonl.
"""

import json
import random
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"

PAGE = """<!doctype html><meta charset=utf-8><title>Blind reading</title>
<style>
body{background:#fbfaf7;color:#1a1a1a;font:20px/1.55 Georgia,serif;margin:0;padding:28px 36px}
.req{max-width:70ch;background:#efece4;padding:14px 18px;border-radius:8px;margin:10px 0 22px;white-space:pre-wrap}
.cols{display:flex;gap:44px;flex-wrap:wrap}.col{flex:1 1 30ch;max-width:70ch}
.col h3{font:600 15px system-ui;letter-spacing:.06em;color:#555;margin:0 0 6px}
.txt{white-space:pre-wrap}mark{background:#ffe9a8;padding:0 1px}
.bar{position:sticky;bottom:0;background:#fbfaf7;padding:16px 0;margin-top:26px;border-top:1px solid #ddd}
button{font:600 17px system-ui;padding:10px 20px;margin-right:12px;border:1px solid #888;border-radius:8px;background:#fff;cursor:pointer}
button:hover{background:#e8f0ff}#n{font:15px system-ui;color:#666}
</style>
<div id=n></div><div class=req id=req></div>
<div class=cols><div class=col><h3>TEXT A</h3><div class=txt id=a></div></div>
<div class=col><h3>TEXT B</h3><div class=txt id=b></div></div></div>
<div class=bar><button onclick="vote('A')">A is better</button><button onclick="vote('B')">B is better</button>
<button onclick="vote('tie')">No real difference</button>
<button onclick="back()" style="float:right;font-weight:400">&larr; Back one pair</button></div>
<script>
let pairs=[],i=0;
async function load(){const r=await fetch('pairs');const d=await r.json();pairs=d.pairs;i=d.done;show()}
function show(){if(i>=pairs.length){n.textContent='Done. All '+pairs.length+' pairs are recorded. Use Back to change a vote, or close this tab.';req.textContent='';a.textContent='';b.textContent='';return}
 const p=pairs[i];n.textContent='Pair '+(i+1)+' of '+pairs.length+'. Which text better serves this request and its reader? (Voting again on a pair replaces your earlier vote.)';
 req.textContent=p.prompt;a.innerHTML=p.a;b.innerHTML=p.b;scrollTo(0,0)}
function back(){if(i>0){i--;show()}}
async function vote(v){await fetch('vote',{method:'POST',body:JSON.stringify({k:pairs[i].k,vote:v})});i++;show()}
load()
</script>"""


def mark_diff(a, b):
    """Escape both texts and wrap the words that differ in <mark>, in both columns alike.
    Applied only when the texts are near-identical, so the marks say where they differ, not which is which."""
    import difflib
    import html
    import re

    ta, tb = re.split(r"(\s+)", a), re.split(r"(\s+)", b)
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    if sm.ratio() < 0.5:
        return html.escape(a), html.escape(b)
    oa, ob = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        xa, xb = html.escape("".join(ta[i1:i2])), html.escape("".join(tb[j1:j2]))
        if op == "equal":
            oa.append(xa); ob.append(xb)
        else:
            oa.append(f"<mark>{xa}</mark>" if xa.strip() else xa)
            ob.append(f"<mark>{xb}</mark>" if xb.strip() else xb)
            if not xa.strip() and xb.strip():
                oa.append("<mark>\u2009</mark>")
            if not xb.strip() and xa.strip():
                ob.append("<mark>\u2009</mark>")
    return "".join(oa), "".join(ob)


def build(name, left, right, ll, rl, seed=329):
    L = {d["id"]: d for d in json.load(open(left))}
    R = {d["id"]: d for d in json.load(open(right))}
    rng = random.Random(seed)
    pairs = []
    for k, pid in enumerate(i for i in L if i in R):
        if L[pid]["text"].strip() == R[pid]["text"].strip():
            continue
        flip = rng.random() < 0.5
        a, b = (R[pid], L[pid]) if flip else (L[pid], R[pid])
        pairs.append({"k": k, "id": pid, "prompt": L[pid]["prompt"], "a": a["text"], "b": b["text"],
                      "a_label": rl if flip else ll, "b_label": ll if flip else rl})
    rng.shuffle(pairs)
    json.dump(pairs, open(OUT / f"{name}_pairs.json", "w"), indent=1)
    print(f"{len(pairs)} pairs -> out/{name}_pairs.json")


def serve(name, port):
    pairs = json.load(open(OUT / f"{name}_pairs.json"))
    votes = OUT / f"{name}_votes.jsonl"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.endswith("pairs"):
                done = len({json.loads(l)["k"] for l in open(votes)}) if votes.exists() else 0
                out = []
                for p in pairs:
                    ha, hb = mark_diff(p["a"], p["b"])
                    out.append({"k": p["k"], "prompt": p["prompt"], "a": ha, "b": hb})
                body = json.dumps({"done": done, "pairs": out}).encode()
                ctype = "application/json"
            else:
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            self.send_response(200); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            v = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with open(votes, "a") as f:
                f.write(json.dumps(v) + "\n")
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

    HTTPServer(("127.0.0.1", port), H).serve_forever()


def exact_ci(k, n, alpha=0.05):
    """Clopper-Pearson interval by bisection on the binomial CDF."""
    from math import comb

    def cdf(x, p):
        return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(x + 1))

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: 1 - cdf(k - 1, p) < alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: cdf(k, p) > alpha / 2)
    return lower, upper


def report(name):
    pairs = {p["k"]: p for p in json.load(open(OUT / f"{name}_pairs.json"))}
    last = {}
    for l in open(OUT / f"{name}_votes.jsonl"):
        v = json.loads(l); last[v["k"]] = v["vote"]
    wins, rows = {}, []
    for k, v in last.items():
        p = pairs[k]
        w = "tie" if v == "tie" else (p["a_label"] if v == "A" else p["b_label"])
        wins[w] = wins.get(w, 0) + 1
        la, lb = len(p["a"].split()), len(p["b"].split())
        shorter = "tie" if v == "tie" or la == lb else ("A" if la < lb else "B")
        rows.append({"id": p["id"], "winner": w, "words_a": la, "words_b": lb,
                     "chose_shorter": None if shorter == "tie" else (v == shorter)})
    cs = [r["chose_shorter"] for r in rows if r["chose_shorter"] is not None]
    res = {"n_voted": len(last), "n_pairs": len(pairs), "wins": wins, "chose_shorter": [sum(cs), len(cs)], "rows": rows}
    labels = [l for l in wins if l != "tie"]
    decided = sum(wins[l] for l in labels)
    for l in labels:
        lo, hi = exact_ci(wins[l], decided)
        res[f"{l}_share_of_decided"] = [wins[l], decided, round(lo, 3), round(hi, 3)]
    groups = sorted({p.get("group", "") for p in pairs.values()} - {""})
    for g in groups:  # e.g. one group per training seed
        gw = {}
        for k, v in last.items():
            p = pairs[k]
            if p.get("group") == g:
                w = "tie" if v == "tie" else (p["a_label"] if v == "A" else p["b_label"])
                gw[w] = gw.get(w, 0) + 1
        dec = sum(n for l, n in gw.items() if l != "tie")
        res[f"group_{g}"] = {"wins": gw, "n_pairs": sum(1 for p in pairs.values() if p.get("group") == g),
                             "intervals": {l: [n, dec, *[round(x, 3) for x in exact_ci(n, dec)]]
                                           for l, n in gw.items() if l != "tie" and dec}}
    json.dump(res, open(OUT / f"{name}_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


def combine(name, *parts):
    """Concatenate built sets in the order given, so the first set is read first. Each part becomes a group."""
    out = []
    for gi, part in enumerate(parts):
        for p in json.load(open(OUT / f"{part}_pairs.json")):
            out.append({**p, "k": gi * 1000 + p["k"], "group": part})
    json.dump(out, open(OUT / f"{name}_pairs.json", "w"), indent=1)
    print(f"{len(out)} pairs -> out/{name}_pairs.json")


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "combine":
        combine(name, *sys.argv[3:])
    elif cmd == "build":
        build(name, *sys.argv[3:7])
    elif cmd == "serve":
        serve(name, int(sys.argv[3]) if len(sys.argv) > 3 else 5329)
    else:
        report(name)
