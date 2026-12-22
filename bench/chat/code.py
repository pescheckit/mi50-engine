#!/usr/bin/env python3
"""Programming tasks as a coding agent sends them: speed per task, and whether the Python that comes back compiles.

Six tasks: a new module, a bug fix in a given file, JavaScript to TypeScript, tests for a given function, a file edit
through a tool call (as opencode does it), and SQL. Production sampling, fixed seeds, thinking off. Every reply is
hashed as in seeds.py. Run on the box: code.py [--url ...] [--seeds 2] [--save out.json]
"""
import argparse, hashlib, json, re, time, urllib.request
p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--save")
p.add_argument("--gen", type=int, default=2000); p.add_argument("--seeds", type=int, default=2); a = p.parse_args()

ORDERS = '''import json
from dataclasses import dataclass
from datetime import date


@dataclass
class Line:
    sku: str
    qty: int
    price: float


@dataclass
class Order:
    id: int
    customer: str
    lines: list
    placed: date
    discount: float = 0.0


def load(path):
    with open(path) as f:
        raw = json.load(f)
    out = []
    for o in raw:
        lines = [Line(l["sku"], l["qty"], l["price"]) for l in o["lines"]]
        out.append(Order(o["id"], o["customer"], lines, date.fromisoformat(o["placed"]), o.get("discount", 0)))
    return out


def subtotal(order):
    total = 0
    for l in order.lines:
        total =+ l.qty * l.price
    return total


def total(order):
    s = subtotal(order)
    return round(s - s * order.discount / 100, 2)


def by_customer(orders):
    res = {}
    for o in orders:
        res.setdefault(o.customer, []).append(o)
    return res


def top_customers(orders, n=3):
    totals = {c: sum(total(o) for o in os) for c, os in by_customer(orders).items()}
    return sorted(totals.items(), key=lambda kv: kv[1])[:n]


def in_month(orders, year, month):
    return [o for o in orders if o.placed.year == year and o.placed.month == month]
'''

CART_JS = '''const TAX = 0.21;

export class Cart {
  constructor(user) {
    this.user = user;
    this.items = new Map();
    this.coupons = [];
  }

  add(product, qty = 1) {
    const cur = this.items.get(product.id);
    if (cur) cur.qty += qty;
    else this.items.set(product.id, { product, qty });
    return this;
  }

  remove(id) {
    this.items.delete(id);
    return this;
  }

  applyCoupon(code, percent) {
    if (this.coupons.some((c) => c.code === code)) throw new Error("coupon already used");
    this.coupons.push({ code, percent });
  }

  subtotal() {
    let s = 0;
    for (const { product, qty } of this.items.values()) s += product.price * qty;
    return s;
  }

  total() {
    const off = this.coupons.reduce((p, c) => p + c.percent, 0);
    const net = this.subtotal() * (1 - Math.min(off, 50) / 100);
    return Math.round(net * (1 + TAX) * 100) / 100;
  }

  toJSON() {
    return { user: this.user.id, items: [...this.items.values()].map((i) => ({ id: i.product.id, qty: i.qty })) };
  }
}
'''

TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file, replacing its whole content.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                         "required": ["path", "content"]}}}]

TASKS = {
    "module": dict(msg="Write a Python module `ratelimit.py` with a thread-safe token-bucket rate limiter: a class with "
                   "acquire(n=1, timeout=None), a decorator for functions, type hints and docstrings. Then a short "
                   "usage example. Output one Python code block.", py=True),
    "bugfix": dict(msg="This file has bugs: subtotal is wrong and top_customers returns the smallest customers. Fix them "
                   "and return the whole corrected file in one Python code block, nothing else.\n\n```python\n" + ORDERS + "```", py=True),
    "typescript": dict(msg="Convert this to TypeScript with interfaces for Product, User, CartItem and Coupon and strict "
                       "types everywhere. Return the whole file in one code block.\n\n```js\n" + CART_JS + "```", py=False),
    "tests": dict(msg="Write pytest tests for load, subtotal, total, top_customers and in_month in this module "
                  "(`orders.py`), using tmp_path for the JSON file. One Python code block.\n\n```python\n" + ORDERS + "```", py=True),
    "toolcall": dict(msg="In orders.py below, rename `by_customer` to `group_by_customer` everywhere and add a function "
                     "`revenue(orders)` that sums total() over all orders. Write the new file with write_file.\n\n"
                     "```python\n" + ORDERS + "```", py=True, tools=True),
    "sql": dict(msg="PostgreSQL tables: customers(id, name, country, created_at), orders(id, customer_id, placed_at, "
                "status), order_lines(order_id, sku, qty, price). Write queries for: revenue per country per month in "
                "2026; the 10 customers with the highest lifetime revenue; customers with no order in the last 90 days; "
                "the average order value by status. Explain each in one line.", py=False),
}

model = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]


def one(t, seed):
    b = dict(model=model, messages=[dict(role="user", content=t["msg"])], max_tokens=a.gen, stream=True,
             stream_options=dict(include_usage=True), seed=seed, temperature=1.0, top_p=.95, top_k=20, min_p=0,
             chat_template_kwargs=dict(enable_thinking=False))
    if t.get("tools"): b["tools"] = TOOLS
    first = last = None; txt = ""; args = ""; n = 0
    req = urllib.request.Request(a.url + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    for l in urllib.request.urlopen(req, timeout=900):
        if not l.startswith(b"data: ") or b"[DONE]" in l: continue
        d = json.loads(l[6:]); n = (d.get("usage") or {}).get("completion_tokens", n)
        for c in d.get("choices", []):
            dl = c.get("delta") or {}
            s = (dl.get("content") or "") + (dl.get("reasoning_content") or dl.get("reasoning") or "")
            for tc in dl.get("tool_calls") or []: s += (tc.get("function") or {}).get("arguments") or ""; args += (tc.get("function") or {}).get("arguments") or ""
            if s: last = time.time(); first = first or last; txt += s
    return n, (last - first) if first else 0, txt, args


def compiles(t, txt, args):
    if t.get("tools"):
        try: src = json.loads(args)["content"]
        except Exception: return False
    else:
        m = re.findall(r"```(?:python|py)?\n(.*?)```", txt, re.S)
        if not m: return False
        src = max(m, key=len)
    try: compile(src, "<reply>", "exec"); return True
    except SyntaxError: return False


one(dict(msg="Say hi."), 1)
res = {}; N = S = 0
for kind, t in TASKS.items():
    n = s = 0; ok = 0; h = hashlib.sha256()
    for seed in range(1, a.seeds + 1):
        k, dt, txt, args = one(t, seed); n += k - 1; s += dt; h.update(txt.encode())
        ok += compiles(t, txt, args) if t["py"] else 1
    N += n; S += s
    res[kind] = dict(tps=round(n / s, 1), tokens=n, ok=f"{ok}/{a.seeds}", text=h.hexdigest()[:10])
    print(f"{kind:10s} {n/s:6.1f} T/s  {n:5d} tokens  {'compiles' if t['py'] else 'answer':8s} {ok}/{a.seeds}  text {res[kind]['text']}", flush=True)
res["all"] = dict(tps=round(N / S, 1), tokens=N); print(f"{'all':10s} {N/S:6.1f} T/s  {N:5d} tokens", flush=True)
if a.save: json.dump(res, open(a.save, "w"), indent=1)
