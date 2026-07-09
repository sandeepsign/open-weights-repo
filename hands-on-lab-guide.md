# Open-Weight LLMs in Production — Hands-On Lab Guide
### Companion to the 1-hour hack session · July 2026

**Hardware assumption:** a laptop with ≥32 GB RAM (Apple Silicon ideal). We use **small-to-mid models locally** — Gemma 4 12B QAT / Gemma 3 12B and Qwen3 30–32B class — and reach **larger frontier-class open models through public APIs** (Fireworks.ai, Z.ai, OpenRouter, DeepSeek).

**The one idea every lab reinforces:** the OpenAI-compatible endpoint is the universal socket. Local runtime, GPU box, private cloud, or public API — same client code, different `base_url`. Once you internalize that, every model on the spectrum is one config line away.

> ⚠️ Model IDs and prices below are correct as of early July 2026 but this ecosystem moves weekly. Verify against each provider's model page before the session.

---

## Lab 0 — Pre-flight (do the day before; ~30 min + download time)

### 0.1 Local runtimes

**LM Studio** — download from lmstudio.ai and install. In the app:
1. Open the **Discover** tab (🔍) and download these models (on Apple Silicon, prefer **MLX** builds; elsewhere use GGUF):
   - `google/gemma-4-12b-qat` — QAT build (~7–8 GB). Our dense workhorse and the model the API/agent labs talk to — it's a *reasoning* model, so it thinks before answering (budget extra tokens).
   - `qwen/qwen3-coder-30b` (Qwen3-Coder-30B-**A3B** — MoE: 30B total, ~3B active) — 4-bit (~18 GB). Our "efficiency beats scale" exhibit.
2. Load Gemma 4 12B QAT once and send a test message so the first-load compile cost is paid before the demo.

**Ollama** — install from ollama.com, then:

```bash
ollama pull gemma3:12b
ollama pull qwen3-coder:30b     # MoE; swap for qwen3:32b (dense) if you want the contrast
ollama run gemma3:12b "Say ready."   # warm it once, then /bye
```

### 0.2 Python client environment

```bash
mkdir ~/hack-session && cd ~/hack-session
python3 -m venv .venv && source .venv/bin/activate
pip install openai rich
```

Yes, the `openai` package — it is the de facto client for *every* provider in this session, including your own laptop.

### 0.3 API keys (all have free/trial tiers)

| Provider | Get a key at | Why it's in the session |
|---|---|---|
| **Fireworks.ai** | fireworks.ai → API Keys | Fast serverless hosting of GLM, DeepSeek, Qwen, Kimi; per-token pricing (we hit `glm-5p2`) |
| **Z.ai** | z.ai/model-api | First-party GLM-5.2 — top open model (AA 51, beats GPT-5.5 on SWE-bench Pro). A Coding Plan key uses the `/api/coding/paas/v4` endpoint (pay-as-you-go `/api/paas/v4` 429s on it) |
| **OpenRouter** | openrouter.ai/keys | One key, every model; also the session's "neutral census" of demand |
| **DeepSeek** (optional) | platform.deepseek.com | The $0.28/M price floor — *and* the "reads your data" teaching moment |

Export them (add to `~/.zshrc` for persistence):

```bash
export FIREWORKS_API_KEY="fw-..."
export ZAI_API_KEY="..."
export OPENROUTER_API_KEY="sk-or-..."
export DEEPSEEK_API_KEY="sk-..."      # optional
```

### 0.4 Agentic harnesses

- **ZCode** (z.ai's desktop Agentic Development Environment): download from zcode.z.ai (macOS/Windows/Linux-beta). Sign in — the trial grants ~5M tokens/day; agent features after trial need a GLM Coding Plan or an API key. Open it once and let it index a folder.
- **Factory.ai Droid**: `curl -fsSL https://app.factory.ai/cli | sh` (or per current docs at docs.factory.ai), then `droid` once to authenticate. Locate its model/BYOK config — we will repoint it in Lab 3.
- **Claude Code** (baseline only): `npm install -g @anthropic-ai/claude-code`.
- **Fallback harness for the fully-local demo:** `pip install aider-chat` — Aider speaks to any OpenAI-compatible endpoint and is the most reliable way to guarantee the zero-egress demo works even if a GUI tool misbehaves.

### 0.5 The demo repo

Unzip `expense-tracker-demo.zip` (shipped with this guide), then make three identical copies:

```bash
unzip expense-tracker-demo.zip && cd demo-repo
python3 -m venv .venv && source .venv/bin/activate && pip install pytest
pytest          # MUST show 2 failed — that's the starting state
cd .. && cp -r demo-repo run-zcode && cp -r demo-repo run-droid && cp -r demo-repo run-local
```

The repo has two planted defects (an off-by-one month filter and a per-item rounding error). The task prompt is in its README — use the *identical wording* with every harness.

### 0.6 Fallback insurance

Screen-record every lab once during rehearsal. Agents stall, Wi-Fi dies, GLM peak hours are contended. A recording you can narrate over converts a dead demo into a smooth one — and a live stall is itself a teachable moment ("this is why you own your eval harness").

---

## Lab 1 — Local Inference (12 min in-session)
### Goal: run two open models on your laptop, understand dense vs MoE, and expose a local API.

**Step 1 — The dense baseline (LM Studio, 3 min).**
Load **Gemma 4 12B QAT**. Prompt:

> "Write a Python function that merges overlapping date ranges. Include edge cases."

Point the audience at the live stats: tokens/sec and RAM. Talking point: a 12B dense model activates **all 12B parameters for every token**.

**Step 2 — The MoE reveal (LM Studio, 4 min).**
Eject Gemma 4; load **Qwen3-Coder-30B-A3B**. Same prompt. Now narrate the two numbers on screen:
- RAM: ~18 GB — you pay memory for all 30B parameters.
- Speed: comparable or *faster* than the 12B — because only **~3B parameters are active** per token.

This is the whitepaper's thesis in silicon: *judge architecture-per-dollar, not size*. The 80B/3B big sibling of this model matches Claude-Sonnet-class coding on a workstation.

**Step 3 — The universal socket (3 min).**
Eject Qwen and reload **Gemma 4 12B QAT** — the model Labs 2–3 will talk to. Then in LM Studio: **Developer tab → Start Server** (default `http://localhost:1234/v1`). From the terminal:

```bash
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/gemma-4-12b-qat",
    "messages": [{"role": "user", "content": "One sentence: why do MoE models run fast?"}]
  }'
```

Say it out loud: *"That's the OpenAI API shape. Remember this URL — an agent will use it in Lab 3."*

**Step 4 — Ollama, the scriptable sibling (2 min).**

```bash
ollama run gemma3:12b "Explain unified memory in one paragraph."
ollama ps                        # see what's resident and where (GPU/CPU)
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma3:12b","messages":[{"role":"user","content":"hi"}]}'
```

Same API shape, port 11434. LM Studio is the cockpit; Ollama is the daemon you put in scripts and CI.

**Mention, don't demo:** AMD **Lemonade Server** gives Ryzen AI / Radeon machines this exact same local OpenAI-compatible endpoint with NPU/GPU acceleration. Pattern, not product, is the lesson — it's now cross-vendor.

**✅ Lab 1 checkpoint:** two models run locally; you know dense vs MoE; `localhost:1234/v1` is live.

---

## Lab 2 — One Client, Every Provider (10 min in-session)
### Goal: hit frontier-class open models too big for the laptop, through public APIs, with ONE script.

**Step 1 — Save this as `spectrum.py` (pre-write it; paste live):**

```python
"""One OpenAI client, five providers, one prompt — the deployment spectrum, now concurrent, streamed, and cost-aware.

Fans out to every provider in parallel, streams each response to measure time-to-first-token and
throughput fairly, estimates cost per call, and prints a side-by-side scoreboard. Still one file,
still `openai` as the only dependency.
"""
import os, time
from typing import Any
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

# price_in / price_out are USD per 1M tokens. Local providers are free (0.0).
# API prices are approximate — verify current rates on each provider's pricing page.
PROVIDERS = {
    "local-lmstudio": dict(
        base_url="http://localhost:1234/v1", api_key="not-needed",
        model="google/gemma-4-12b-qat", price_in=0.0, price_out=0.0),
    "local-ollama": dict(
        base_url="http://localhost:11434/v1", api_key="not-needed",
        model="gemma3:12b", price_in=0.0, price_out=0.0),
    "fireworks-deepseek": dict(
        base_url="https://api.fireworks.ai/inference/v1",
        api_key=os.environ.get("FIREWORKS_API_KEY", ""),
        model="accounts/fireworks/models/glm-5p2",            # verified against /v1/models on this account
        price_in=0.55, price_out=2.19),
    "zai-glm": dict(
        base_url="https://api.z.ai/api/coding/paas/v4",       # Coding Plan endpoint; /api/paas/v4 is pay-as-you-go and 429s on a Coding Plan key
        api_key=os.environ.get("ZAI_API_KEY", ""),
        model="glm-5.2",                                      # verified working against /api/coding/paas/v4
        price_in=0.60, price_out=2.20),
    "openrouter-kimi": dict(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        model="moonshotai/kimi-k2.6",                         # check openrouter.ai/models for the slug
        price_in=0.60, price_out=2.50),
}

PROMPT = "In exactly 3 bullet points, explain when self-hosting an LLM beats using an API."
MAX_TOKENS = 800   # reasoning models (e.g. gemma-4-qat) spend tokens thinking before answering


def stream_completion(client, cfg):
    """Open a streaming chat completion, retrying once without stream_options for servers that reject it."""
    kwargs = dict(
        model=cfg["model"],
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=MAX_TOKENS,
        stream=True,
    )
    try:
        return client.chat.completions.create(stream_options={"include_usage": True}, **kwargs)
    except Exception:
        # Some local OpenAI-compatible servers 400 on unknown params — fall back without usage.
        return client.chat.completions.create(**kwargs)


def run_provider(name, cfg):
    """Call one provider, streaming, and return a metrics dict. Never raises — failures land in ['error']."""
    result: dict[str, Any] = dict(
        name=name, model=cfg["model"], ttft=None, total=None, tps=None,
        out_tokens=None, out_exact=False, cost=None, text="", error=None)
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
    content, reasoning, chunks, usage = [], [], 0, None
    t0 = time.perf_counter()
    try:
        for chunk in stream_completion(client, cfg):
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue                                       # usage-only final chunk carries no choices
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            think = getattr(delta, "reasoning_content", None)
            if piece or think:
                if result["ttft"] is None:                     # first visible token — the responsiveness metric
                    result["ttft"] = time.perf_counter() - t0
                chunks += 1
            if piece:
                content.append(piece)
            if think:
                reasoning.append(think)
        result["total"] = time.perf_counter() - t0
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        return result

    # Reasoning models put the answer in `content`; if the token budget ran out mid-thought,
    # `content` is empty and only `reasoning_content` is populated — fall back so output is never blank.
    text = "".join(content).strip()
    if not text and reasoning:
        text = "[no content; showing reasoning]\n" + "".join(reasoning).strip()
    result["text"] = text

    # Prefer exact usage; otherwise approximate output tokens by streamed-chunk count (marked with ~).
    if usage is not None:
        prompt_tok, comp_tok = usage.prompt_tokens, usage.completion_tokens
        result["out_tokens"], result["out_exact"] = comp_tok, True
        result["cost"] = (prompt_tok * cfg["price_in"] + comp_tok * cfg["price_out"]) / 1e6
    else:
        result["out_tokens"] = chunks                          # rough: no tokenizer available
        result["cost"] = None                                  # can't price without a real token count

    gen_time = (result["total"] or 0) - (result["ttft"] or 0)
    if result["out_tokens"] and gen_time > 0:
        result["tps"] = result["out_tokens"] / gen_time
    return result


def scoreboard(results):
    """Render an aligned, best-marked comparison table. A trailing * flags the best value in a column."""
    ok = [r for r in results if r["error"] is None]

    def best(key, fn):
        vals = [r[key] for r in ok if r[key] is not None]
        return fn(vals) if vals else None

    winners = dict(
        ttft=best("ttft", min), total=best("total", min),
        tps=best("tps", max), cost=best("cost", min),
    )

    def mark(val, key, txt):
        return txt + ("*" if val is not None and val == winners[key] else " ")

    def fmt(r):
        if r["error"]:
            return (r["name"], r["model"][:24], "—", "—", "—", "—", "—", r["error"][:34])
        ttft = mark(r["ttft"], "ttft", f"{r['ttft']:.2f}s" if r["ttft"] is not None else "—")
        total = mark(r["total"], "total", f"{r['total']:.2f}s" if r["total"] is not None else "—")
        tps = mark(r["tps"], "tps", f"{r['tps']:.1f}" if r["tps"] is not None else "—")
        out = f"{'' if r['out_exact'] else '~'}{r['out_tokens']}" if r["out_tokens"] is not None else "—"
        if r["cost"] is None:
            cost = "n/a"
        elif r["cost"] == 0:
            cost = "free"
        else:
            cost = mark(r["cost"], "cost", f"${r['cost']:.4f}").strip()
        return (r["name"], r["model"][:24], ttft, total, tps, out, cost, "ok")

    rows = [("PROVIDER", "MODEL", "TTFT", "TOTAL", "TOK/S", "OUT", "COST", "STATUS")]
    rows += [fmt(r) for r in results]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    line = lambda row: "  ".join(c.ljust(widths[i]) for i, c in enumerate(row))
    print("\n" + line(rows[0]))
    print("  ".join("-" * w for w in widths))
    for row in rows[1:]:
        print(line(row))
    print("\n* = best in column  ·  ~ = token count approximated from stream")


def main():
    # Fan out: one thread per provider. Network I/O is blocking, so threads give true parallelism.
    with ThreadPoolExecutor(max_workers=len(PROVIDERS)) as pool:
        futures = {pool.submit(run_provider, n, c): n for n, c in PROVIDERS.items()}
        results = [f.result() for f in futures]

    results.sort(key=lambda r: (r["error"] is not None, r["ttft"] if r["ttft"] is not None else 1e9))
    scoreboard(results)

    for r in results:
        if r["error"]:
            print(f"\n=== {r['name']} FAILED: {r['error']} ===")
        else:
            print(f"\n=== {r['name']} ===")
            print(r["text"][:400] or "[empty response]")


if __name__ == "__main__":
    main()
```

**Step 2 — Run it: `python spectrum.py`.** All five providers fire **concurrently** (one thread each), each response is **streamed** so you measure time-to-first-token and tokens/sec fairly, and a **scoreboard** prints with the best value in each column starred and an estimated cost per call. While outputs stream in, narrate the punchline: **the only thing that changed between your laptop and a frontier-class open model in a datacenter is `base_url` and `model`.** No SDK swap, no vendor lock. This is why the whitepaper says switching friction is gone and "routing is the strategy."

**Step 3 — Read the receipts (audience exercise, 3 min).**
The script already prints TTFT, tokens/sec, and an estimated `$` cost per call in its scoreboard. Have attendees transcribe their own run into this table and add the data-policy column from the providers' ToS pages:

| Provider / model | Latency (TTFT / total) | $ / M output tokens | Data policy note |
|---|---|---|---|
| localhost · gemma-4-12b-qat | ___ | $0 marginal (your silicon) | Never leaves the machine |
| Fireworks · GLM-5.2 | ___ | ~$2.19 (`price_out` in script) | US-hosted, no training on inputs (verify ToS) |
| Z.ai · GLM-5.2 | ___ | ~$2.20 (Coding Plan endpoint) | First-party; PRC jurisdiction — check retention terms |
| OpenRouter · Kimi K2.6 | ___ | ~$2.50 (varies by upstream host) | Router — policy is the *host's*, read the routing tag |
| Closed flagship (reference) | — | $25–30 | — |

Two teaching moments hiding in the table: (1) the 6–100x price wedge is real and visible in your own terminal — the scoreboard stars the cheapest and fastest for you; (2) **"cheap" can have a data cost** — a first-party API (e.g. DeepSeek, or Z.ai's own endpoint) may train on or retain your inputs; Western hosts of the same open weights typically charge more for a no-training guarantee. Same model, different deployment, different risk. *That's* why deployment is a first-class decision.

**✅ Lab 2 checkpoint:** one script, five providers; you've personally measured the price/latency wedge.

---

## Lab 3 — The Agentic Harness Layer (15 min in-session)
### Goal: same broken repo, three harnesses; prove harness and model are separate decisions.

The task, verbatim, every time (it's in the repo README):

> "The test suite is failing. Find the bug(s) in the monthly report logic, fix them, and run the tests to verify. Do not change the tests."

**Run A — ZCode + GLM-5.2 (6 min).**
1. Open ZCode → open the `run-zcode` folder as a workspace.
2. Start in **Confirm Before Changes** mode (never demo full-auto to a room).
3. Create a Goal: `/goal` + the task prompt.
4. Narrate the loop as it happens: plan → read `report.py` → edit → run `pytest` → verify. Show the Git review pane before approving.
5. If your phone is set up: send a follow-up instruction from Telegram mid-run. Reliable crowd-pleaser.
6. One honest sentence for the room: the GLM-5.2 *weights* are MIT and public; the ZCode *harness* is closed-source and its orchestration runs through Z.ai — a governance distinction enterprises must price in.

**Run B — Droid, BYOK (4 min).**
1. `cd run-droid && droid`
2. Give the identical prompt. Let it work.
3. The point to hammer: Droid is **provider-agnostic**. Open its model settings and show that the *same harness* can be backed by Anthropic, OpenAI, or an open model behind any compatible endpoint. Harness ≠ model.

**Run C — The zero-egress loop (5 min). The capstone.**
Point a harness at the **LM Studio server from Lab 1**:

```bash
cd run-local && source .venv/bin/activate
export OPENAI_API_BASE=http://localhost:1234/v1
export OPENAI_API_KEY=local
aider --model openai/google/gemma-4-12b-qat --no-show-model-warnings \
      expense_tracker/report.py tests/test_report.py
# then paste the task prompt at the aider chat
```

(If Droid's BYOK accepts a custom base URL, doing this in Droid is even stronger — same harness as Run B, now with zero egress.)

While the local model works, deliver the line: **"Wi-Fi off. Every token generated by this laptop. This is Airbnb's Chesky defending Qwen to Congress — 'an open-source model does not have access to data' — running live on a machine you own."**

Expectation-setting: the 12B local model may need a nudge or a retry where GLM-5.2 one-shots it. That gap *is the lesson* — capability tiering is real, which is exactly why you route per workload instead of picking one answer.

**✅ Lab 3 checkpoint:** three harnesses, three models, one repo — and one of the runs never touched the internet.

---

## Capstone — Route Your Own Workload (5 min, interactive)

Take 2–3 audience workloads and walk them through the five-question router (from the whitepaper's Exhibit 9):

1. **Hard data-sovereignty or residency mandate** (DORA / ITAR / sector rules)? → **Self-host open.** Question settled.
2. **Frontier-grade long-horizon agentic reasoning** (20+ dependent steps)? → **Closed flagship API.** Premium justified — this is the surviving closed edge.
3. **Volume high and steady enough to clear self-host break-even** (~2B steady tokens/mo vs frontier API, incl. 3–5x eng. cost)? → **Open wins on economics** (self-host or hosted open API).
4. **Deep customization, offline operation, or version stability needed?** → **Open-weight.** Control is the product.
5. **None decisive?** → **Default: closed API.** Operational simplicity is free.

Write the routed answers on screen. The visible output is a **portfolio** — different answers for different workloads — which is the entire thesis of the session.

**Monday-morning homework (leave on screen):** benchmark your top 3 workloads on two open models *on your own eval harness* this quarter; track **cost-per-completed-task**, not per-token; re-baseline quarterly against OpenRouter's public rankings.

---

## Appendix A — Troubleshooting

| Symptom | Fix |
|---|---|
| LM Studio model won't load / OOM | Drop to a smaller quant (Q4 → Q3) or eject other models first; close browsers |
| Local server refuses connections | Check the Developer-tab toggle; confirm port 1234 (LM Studio) / 11434 (Ollama) |
| Fireworks/OpenRouter 404 on model | Model IDs rotate — copy the exact ID from the provider's live model page |
| Z.ai slow or erroring at peak | Known capacity contention (esp. 14:00–18:00 CST); use the recording + say why out loud |
| ZCode agent stalls on a tool call | Reported behavior at launch; cancel, restart the goal, or narrate over the rehearsal recording |
| Aider ignores the local model | Ensure `OPENAI_API_BASE` is exported in the *same shell*; model name must match LM Studio's loaded ID |
| Agent "fixes" by editing tests | Reject the diff, re-prompt with "do not change the tests" emphasized — and tell the room this reward-hacking instinct is exactly why human review gates exist |

## Appendix B — What to hand out
The slide deck (PDF export), this guide, `expense-tracker-demo.zip`, and a one-pager of the five-question router. Add links: lmstudio.ai, ollama.com, fireworks.ai/models, z.ai, openrouter.ai/models, zcode.z.ai, docs.factory.ai, aider.chat.
