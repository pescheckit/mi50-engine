#!/usr/bin/env python3
"""Long-context coding-agent bench: decode and prompt speed at 50-80K tokens, with reply hashes.

A coding agent (opencode-like system prompt and tools) has read ~50K tokens of Ruby's own source through tool calls.
Then TURNS follow-up turns: each adds a fixed tool call, its result (part of another file, ~3-4K tokens) and a user
ask; the model's real reply goes into the history as an agent sends it (a tool call it makes gets a fixed "not
available" result). The prompt grows to ~75-80K and ~95 % of every prompt after the first is the card's cached
prefix, as in live use. Arms that write the same replies therefore send the same prompts.

Every reply is hashed (per run: seeded sampling with Qwen's values for each seed, and greedy), so two arms that print
the same hashes wrote the same text. Speeds are the server's own timings (predicted_per_second, prompt_ms).

  agent.py [--url http://127.0.0.1:8080/v1] [--seeds 2] [--greedy 1] [--gen 1024] [--mode long|short] [--save f.json]
--mode short: the same turns, each on top of only the system prompt, tools and task (2-7K tokens): the short-context
reference for the same kind of replies.
--replay: replies go back exactly as a client sends them (reasoning_content, content and tool_calls as the server
returned them, null content kept), a glob tool with array / boolean / integer arguments, and each turn's fixed step is
two parallel tool calls (read_file with offset and limit, glob with exclude and include_hidden). Prints per turn the
tokens re-read beyond what the turn added ("reread": a re-rendered history that tokenizes differently than cached).
Different prompts than the default mode, so its hashes are its own.
The files read come from Ruby's v2.2.2 source as published upstream: corpus.sh fetches it (--corpus, default
$CORPUS or ./corpus beside this file).
"""
import argparse, hashlib, json, os, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080/v1"); p.add_argument("--save")
p.add_argument("--gen", type=int, default=1024); p.add_argument("--seeds", type=int, default=2)
p.add_argument("--greedy", type=int, default=1); p.add_argument("--mode", default="long", choices=["long", "short"])
p.add_argument("--turns", type=int, default=6); p.add_argument("--think", type=int, default=0); p.add_argument("--dump"); p.add_argument("--quiet", action="store_true")
p.add_argument("--replay", action="store_true")
p.add_argument("--corpus", default=os.environ.get("CORPUS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus"))
a = p.parse_args()
C = a.corpus
if not os.path.isfile(os.path.join(C, "src/core/ckpt.h")): raise SystemExit(f"no corpus at {C}: run corpus.sh first")
def rd(f): return open(os.path.join(C, f)).read()
def rdcap(f, cap=10000):   # a follow-up turn reads at most ~cap characters (whole lines), as an agent reads part of a file
    out = ""
    for l in rd(f).splitlines(True):
        if len(out) + len(l) > cap: break
        out += l
    return out

SYSTEM = """You are an expert software engineer working as an interactive coding agent in the user's repository.
You have tools to read files, search the code, run shell commands and edit files. Use them instead of guessing.

# How you work
- Before you change code, read the files involved and the code around the change. Follow the existing style,
  naming and structure of the file you edit. Never invent APIs: check how the code base already does a thing.
- Keep changes minimal and focused on what was asked. Do not refactor unrelated code, rename things or reformat.
- When you edit, use edit_file with an exact old string and its replacement, or write_file for a whole new file.
- After a change, say in one or two sentences what you changed and why. Do not repeat the whole file back unless
  the user asks for it.
- If a request is ambiguous, state your assumption and go ahead; do not stop to ask unless you cannot proceed.
- Prefer clear, direct explanations. Use code blocks with the language for code. Use file:line references.
- This repository is a GPU inference engine for AMD gfx906 (MI50/MI60) written in C++ and HIP. Kernels are in
  src/kernels and src/models/<model>/*.hip / *.inc; the host side is in src/core and tools/. Settings are read from
  environment variables named G9_* through env_int/env_flag helpers; every new switch must default to the current
  behaviour so that replies stay the same unless the user turns it on.
- Performance matters: the decode loop runs a few hundred kernels per token; avoid host synchronisation, extra
  allocations and extra launches on the hot path. Correctness matters more: a speed change must not change output.
- Never commit, push or run destructive commands unless asked.

# Tool use
- Call tools with valid JSON arguments matching their schema. You can call several tools in one turn.
- Paths are relative to the repository root.
- Shell commands run in a sandbox without network access, with a 120 s timeout.
"""
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository. Returns its content.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the repo root"},
                    "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search file contents with a regular expression.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact string in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"},
                    "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file, replacing its whole content.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
]
if a.replay:
    TOOLS.append({"type": "function", "function": {"name": "glob", "description": "List files matching a glob pattern.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "exclude": {"type": "array", "items": {"type": "string"}},
                       "include_hidden": {"type": "boolean"}, "max_results": {"type": "integer"}}, "required": ["pattern"]}}})
TASK = ("I want to understand and speed up how Qwen4 decodes with MTP drafts in this engine, especially in long agent "
        "conversations. Start by reading the main Qwen4 files, the speculative-decoding control and the checkpoint code, "
        "then I'll ask you about specific parts.")
BASE = [("src/models/qwen4-35b-a3b/qwen4.inc", "I'll start with the model's main file."),
        ("src/models/qwen4-35b-a3b/qwen4_dec.inc", "Next, the decode path."),
        ("src/models/qwen4-35b-a3b/qwen4_slots.inc", "The slot handling."),
        ("src/core/spec_ctl.h", "Now the speculative decoding control."),
        ("src/core/ckpt.h", "And the checkpoint interface."),
        ("src/models/qwen4-35b-a3b/qwen4_qsa.inc", "Finally the sparse attention used at long context.")]
NOTOOL = " Everything you need is above: answer now in text, without calling any tool."
TURNS = [
    ("src/core/mtp_head.cpp", "Explain how the MTP head file is loaded and how the draft depth and gap are chosen. "
     "List every setting involved with its default and where it is read." + NOTOOL,
     "I explained how the head file is loaded and listed the depth and gap settings with their defaults."),
    ("src/models/qwen4-35b-a3b/rs_mtp.inc", "Add an environment switch G9_MTP_MAXD that caps the draft depth in the "
     "draft loop (0 = no cap, the default). Write the complete new rs_mtp.inc with one write_file call; do not read or "
     "search anything else first.", "I wrote the new rs_mtp.inc with the G9_MTP_MAXD cap; it defaults to no cap."),
    ("src/models/qwen4-35b-a3b/qwen4_verify_batch.inc", "Walk me through one verify pass with three drafts, step "
     "by step: which kernels run, what each reads, and where you expect the time to go at 70K tokens of context." + NOTOOL,
     "I walked through the verify pass and where its time goes at long context."),
    ("src/core/ckpt.cpp", "A colleague reports that checkpoints taken after a chat was truncated are sometimes "
     "kept and reused. Explain where in the code above that could happen, then give the fix as a unified diff." + NOTOOL,
     "I pointed out where stale checkpoints can survive a truncation and gave a diff that drops them."),
    ("src/models/qwen4-35b-a3b/qwen4_r6.inc", "Rewrite the spin-wait in this file so it gives up after a time "
     "limit and reports which kernel stalled. Return the whole new file in one code block." + NOTOOL,
     "I rewrote the spin-wait with a time limit that names the stalled kernel."),
    ("src/core/config.cpp", "Summarise this file for the README in ten bullet points, then write a short test "
     "plan for it: what to run, on which hardware, and what result proves it works." + NOTOOL,
     "I summarised config.cpp and wrote a test plan."),
][:a.turns]
if a.replay:   # a turn whose reply is parallel tool calls with array / boolean / integer arguments, re-sent on the next turn
    TURNS.insert(1, ("src/core/spec_ctl.h", "In one turn, call glob for every .inc and .hip file under src/models (exclude "
                     "third_party/** and build/**, include hidden files, at most 200 results) and, in parallel, grep for "
                     "\"G9_MTP\" in src/core. Make both tool calls now, nothing else.", ""))
    TURNS = TURNS[:a.turns + 1]

def call(i, name, args): return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                                 "function": {"name": name, "arguments": json.dumps(args)}}]}
def pcall(i, calls):   # parallel tool calls in one assistant message
    return {"role": "assistant", "content": None, "tool_calls": [{"id": f"call_{i}_{j}", "type": "function",
            "function": {"name": n, "arguments": json.dumps(x)}} for j, (n, x) in enumerate(calls)]}
def globres(pat, cap=50):   # what the glob call would list: files under src/ with that extension, sorted
    ext = os.path.splitext(pat)[1]
    hits = sorted(os.path.relpath(os.path.join(d, f), C) for d, _, fs in os.walk(os.path.join(C, "src")) for f in fs if f.endswith(ext))
    return "\n".join(hits[:cap])
def tool(i, out): return {"role": "tool", "tool_call_id": f"call_{i}", "content": out}

def history():
    m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    if a.mode == "short": return m
    for i, (f, say) in enumerate(BASE):
        c = call(i, "read_file", {"path": f}); c["content"] = say; m += [c, tool(i, rd(f))]
        if i == 2:   # a search in between, as agents do
            g = "\n".join(f"{f2}:{n+1}:{l.strip()}" for f2 in [x[0] for x in BASE[:3]] for n, l in enumerate(rd(f2).splitlines()) if "MTP" in l or "mtp" in l)
            m += [call(100, "grep", {"pattern": "mtp|MTP", "path": "src/models/qwen4-35b-a3b"}), tool(100, g)]
    m.append({"role": "assistant", "content": "I've read the Qwen4 model files, the speculative-decoding control and the "
              "checkpoint and configuration headers. Ask me about any part."})
    return m

model = json.load(urllib.request.urlopen(a.url + "/models", timeout=20))["data"][0]["id"]
def one(msgs, think, seed):
    b = dict(model=model, messages=msgs, tools=TOOLS, max_tokens=a.gen, stream=False, chat_template_kwargs=dict(enable_thinking=think))
    if seed is None: b.update(temperature=0.0, top_k=1)
    else: b.update(seed=seed, temperature=1.0, top_p=.95, top_k=20, min_p=0)
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/chat/completions", json.dumps(b).encode(),
                                         {"Content-Type": "application/json"}), timeout=1800))
    m = r["choices"][0]["message"]
    txt = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "") + "\x00" + json.dumps([tc.get("function") for tc in m.get("tool_calls") or []])   # ids are random
    return r["timings"], r["usage"], txt, m

one([{"role": "user", "content": "Say hi."}], False, 1)
runs = [("seed%d" % s, s) for s in range(1, a.seeds + 1)] + [("greedy%d" % g, None) for g in range(a.greedy)]
res = {"mode": a.mode, "gen": a.gen, "think": a.think, "replay": a.replay, "runs": {}}; G = GT = P = PT = CY = RR = RRN = B0 = BT = 0
for rn, seed in runs:
    msgs = history(); h = hashlib.sha256(); rows = []; prev_end = 0
    for k, (f, ask, said) in enumerate(TURNS):
        if a.replay:
            gp = "src/**/*" + os.path.splitext(f)[1]
            pc = pcall(200 + k, [("read_file", {"path": f, "offset": 1, "limit": 400}),
                                 ("glob", {"pattern": gp, "exclude": ["third_party/**", "build/**"], "include_hidden": True, "max_results": 50})])
            turn = [pc, tool(0, rdcap(f)), tool(0, globres(gp)), {"role": "user", "content": ask}]
            turn[1]["tool_call_id"] = f"call_{200 + k}_0"; turn[2]["tool_call_id"] = f"call_{200 + k}_1"
        else:
            turn = [call(200 + k, "read_file", {"path": f}), tool(200 + k, rdcap(f)), {"role": "user", "content": ask}]
        if a.mode == "short": msgs = history()
        msgs += turn
        t, u, txt, m = one(msgs, bool(a.think), seed)
        if a.dump: open(a.dump, "a").write(f"===== {rn} t{k}\n{txt}\n")
        h.update(txt.encode()); th = hashlib.sha256(txt.encode()).hexdigest()[:8]
        acc = t.get("draft_accepted_per_cycle", 0)
        added = u["prompt_tokens"] - prev_end if prev_end else None   # tokens this turn added after the last reply
        reread = max(0, t["prompt_n"] - added) if added is not None else 0
        RR += reread; RRN += reread > 64
        prev_end = u["prompt_tokens"] + t["predicted_n"]
        row = dict(turn=k, ctx=u["prompt_tokens"], new=t["prompt_n"], cached=t["cache_n"], pp=round(t["prompt_n"] / max(t["prompt_ms"], 1e-9) * 1e3, 1),
                   prompt_s=round(t["prompt_ms"] / 1e3, 2), reread=reread, gen=t["predicted_n"], tg=round(t["predicted_per_second"], 1), acc=round(acc, 2), text=th)
        rows.append(row)
        if k == 0 and a.mode == "long": B0 += t["prompt_n"]; BT += t["prompt_ms"]
        if k > 0 or a.mode == "short": P += t["prompt_n"]; PT += t["prompt_ms"]   # turn 0 of long mode reads the whole base: reported, not in the follow-up average
        G += t["predicted_n"]; GT += t["predicted_ms"]
        if acc: CY += t["predicted_n"] / (1 + acc)
        if not a.quiet: print(f"{rn:8s} t{k} ctx {row['ctx']:6d} new {row['new']:6d} pp {row['pp']:7.1f} T/s  gen {row['gen']:5d} tg {row['tg']:6.1f} T/s  acc {row['acc']:.2f}  {th}" + (f"  reread {reread}" if a.replay else ""), flush=True)
        # the real reply goes into the history, as an agent sends it; a tool call gets a fixed result
        if a.replay:   # as a client sends it back: the server's fields, unchanged
            am = {"role": "assistant", "content": m.get("content")}
            if m.get("reasoning_content") is not None: am["reasoning_content"] = m["reasoning_content"]
            if m.get("tool_calls"): am["tool_calls"] = m["tool_calls"]
        else:
            am = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"): am["tool_calls"] = m["tool_calls"]
        msgs.append(am)
        for tc in m.get("tool_calls") or []:
            msgs.append(tool(0, "Not available in this session: answer from the files you have already read.")); msgs[-1]["tool_call_id"] = tc.get("id", "call_0")
    res["runs"][rn] = dict(text=h.hexdigest()[:10], turns=rows)
    print(f"{rn:8s} text {h.hexdigest()[:10]}", flush=True)
res["reread"] = RR; res["reread_turns"] = RRN
res["tg"] = round(G / GT * 1e3, 1); res["gen_tokens"] = G; res["pp_followup"] = round(P / PT * 1e3, 1) if PT else None
res["pp_first"] = round(B0 / BT * 1e3, 1) if BT else None   # turn 0: the whole base read at once (no cache)
res["acc"] = round(G / CY - 1, 2) if CY else None             # drafts accepted per MTP cycle, over all turns
print(f"ALL {a.mode}: decode {res['tg']} T/s over {G} tokens, {res['acc']} drafts a cycle; follow-up prompts {res['pp_followup']} T/s; first prompt {res['pp_first']} T/s; "
      f"hashes {' '.join(r['text'] for r in res['runs'].values())}" + (f"; re-read {RR} tokens in {RRN} turns" if a.replay else ""), flush=True)
if a.save: json.dump(res, open(a.save, "w"), indent=1)
