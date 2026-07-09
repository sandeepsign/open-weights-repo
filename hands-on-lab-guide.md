# Open-Weight LLMs in Production — Hands-On Lab Guide
### Companion to the 1-hour hack session · July 2026

**Hardware assumption:** a laptop with ≥32 GB RAM (Apple Silicon ideal). We use **small-to-mid models locally** — Gemma 3 12B and Qwen3 30–32B class — and reach **larger frontier-class open models through public APIs** (Fireworks.ai, Z.ai, OpenRouter, DeepSeek).

**The one idea every lab reinforces:** the OpenAI-compatible endpoint is the universal socket. Local runtime, GPU box, private cloud, or public API — same client code, different `base_url`. Once you internalize that, every model on the spectrum is one config line away.

> ⚠️ Model IDs and prices below are correct as of early July 2026 but this ecosystem moves weekly. Verify against each provider's model page before the session.

---

## Lab 0 — Pre-flight (do the day before; ~30 min + download time)

### 0.1 Local runtimes

**LM Studio** — download from lmstudio.ai and install. In the app:
1. Open the **Discover** tab (🔍) and download these models (on Apple Silicon, prefer **MLX** builds; elsewhere use GGUF):
   - `google/gemma-3-12b` — 4-bit quant (~7–8 GB). Our fast, dense workhorse.
   - `qwen/qwen3.6-35b-a3b` (Qwen3.6 35B — MoE: 35B total, ~3B active) — 4-bit (~20 GB). Our "efficiency beats scale" exhibit.
2. Load Gemma 3 12B once and send a test message so the first-load compile cost is paid before the demo.

**Ollama** — install from ollama.com, then:

```bash
ollama pull gemma3:12b
ollama pull qwen3.6:35b-a3b     # if this tag isn't published yet, any Qwen3.x MoE tag works — Ollama is the CLI demo, not the star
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
| **Fireworks.ai** | fireworks.ai → API Keys | Fast serverless hosting of DeepSeek, Qwen, Kimi, GLM; per-token pricing |
| **Z.ai** | z.ai/model-api | First-party GLM-5.2 — the top open model (AA 51, beats GPT-5.5 on SWE-bench Pro) |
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

Unzip `expense-tracker-demo.zip` (shipped with this guide) **inside `~/hack-session`** — the same working folder from step 0.2 — then make three identical copies, one per harness:

```bash
cd ~/hack-session && source .venv/bin/activate   # the venv from step 0.2
pip install pytest
unzip expense-tracker-demo.zip
cd demo-repo && pytest          # MUST show 2 failed — that's the starting state
cd ~/hack-session
cp -r demo-repo run-zcode
cp -r demo-repo run-droid
cp -r demo-repo run-local
```

(One shared venv at `~/hack-session/.venv` serves all labs — don't create per-repo venvs; copied venvs carry hard-coded paths and confuse the agents' test runs.)

You now have this layout — Lab 3 uses these three `run-*` folders so each agent starts from identical clean state:

```
~/hack-session/
├── demo-repo/     ← pristine reference copy (never touched by an agent)
├── run-zcode/     ← Lab 3, Run A
├── run-droid/     ← Lab 3, Run B
└── run-local/     ← Lab 3, Run C
```

The repo has two planted defects (an off-by-one month filter and a per-item rounding error). The task prompt is in its README — use the *identical wording* with every harness.

### 0.6 Fallback insurance

Screen-record every lab once during rehearsal. Agents stall, Wi-Fi dies, GLM peak hours are contended. A recording you can narrate over converts a dead demo into a smooth one — and a live stall is itself a teachable moment ("this is why you own your eval harness").

---

## Lab 1 — Local Inference (12 min in-session)
### Goal: run two open models on your laptop, understand dense vs MoE, and expose a local API.

**Step 1 — The dense baseline (LM Studio, 3 min).**
Load **Gemma 3 12B**. Prompt:

> "Write a Python function that merges overlapping date ranges. Include edge cases."

Point the audience at the live stats: tokens/sec and RAM. Talking point: a 12B dense model activates **all 12B parameters for every token**.

**Step 2 — The MoE reveal (LM Studio, 4 min).**
Eject Gemma; load **Qwen3.6-35B-A3B**. Same prompt. Now narrate the two numbers on screen:
- RAM: ~20 GB — you pay memory for all 35B parameters.
- Speed: comparable or *faster* than the 12B — because only **~3B parameters are active** per token.

This is the whitepaper's thesis in silicon: *judge architecture-per-dollar, not size*. The same Qwen family's 80B/3B Qwen3-Coder-Next matches Claude-Sonnet-class coding on a workstation.

**Step 3 — The universal socket (3 min).**
In LM Studio: **Developer tab → Start Server** (default `http://localhost:1234`). Then from the terminal:

```bash
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen/qwen3.6-35b-a3b",
    "messages": [{"role": "user", "content": "One sentence: why do MoE models run fast?"}]
  }'
```

Say it out loud: *"That's the OpenAI API shape. Remember this URL — an agent will use it in Lab 3."*

> **Note — two endpoint styles:** LM Studio also exposes its own native REST API (`/api/v1/chat`, with `input`/`system_prompt` fields). It's handy for quick manual curls, but everything in this session uses the **OpenAI-compatible** endpoint (`/v1/chat/completions`) — that's the shape agents, `spectrum.py`, and Aider all speak. The model ID is the same in both: `qwen/qwen3.6-35b-a3b` (copy it exactly from LM Studio's server page — it must match the loaded model).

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
"""One OpenAI client, five providers, one prompt — the deployment spectrum in 40 lines."""
import os, time
from openai import OpenAI

PROVIDERS = {
    "local-lmstudio": dict(
        base_url="http://localhost:1234/v1", api_key="not-needed",
        model="qwen/qwen3.6-35b-a3b"),
    "local-ollama": dict(
        base_url="http://localhost:11434/v1", api_key="not-needed",
        model="gemma3:12b"),
    "fireworks-deepseek": dict(
        base_url="https://api.fireworks.ai/inference/v1",
        api_key=os.environ["FIREWORKS_API_KEY"],
        model="accounts/fireworks/models/deepseek-v4"),      # check fireworks.ai/models for the current ID
    "zai-glm": dict(
        base_url="https://api.z.ai/api/paas/v4",
        api_key=os.environ["ZAI_API_KEY"],
        model="glm-5.2"),                                     # check z.ai docs for the current ID
    "openrouter-kimi": dict(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        model="moonshotai/kimi-k2.6"),                        # check openrouter.ai/models for the slug
}

PROMPT = "In exactly 3 bullet points, explain when self-hosting an LLM beats using an API."

for name, cfg in PROVIDERS.items():
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=cfg["model"],
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=200,
        )
        dt = time.time() - t0
        u = r.usage
        print(f"\n=== {name}  ({dt:.1f}s, {u.completion_tokens} out-tokens) ===")
        print(r.choices[0].message.content.strip()[:400])
    except Exception as e:
        print(f"\n=== {name} FAILED: {e} ===")
```

**Step 2 — Run it: `python spectrum.py`.** While outputs stream in, narrate the punchline: **the only thing that changed between your laptop and a frontier-class open model in a datacenter is `base_url` and `model`.** No SDK swap, no vendor lock. This is why the whitepaper says switching friction is gone and "routing is the strategy."

**Step 3 — Read the receipts (audience exercise, 3 min).**
Have attendees fill this in from their own run + the providers' pricing pages:

| Provider / model | Latency | $ / M output tokens | Data policy note |
|---|---|---|---|
| localhost · Qwen3.6-35B-A3B | ___ | $0 marginal (your silicon) | Never leaves the machine |
| Fireworks · DeepSeek V4 | ___ | ~$0.30–0.90 | US-hosted, no training on inputs (verify ToS) |
| Z.ai · GLM-5.2 | ___ | ~$4.40 | First-party; PRC jurisdiction — check retention terms |
| OpenRouter · Kimi K2.6 | ___ | varies by upstream host | Router — policy is the *host's*, read the routing tag |
| Closed flagship (reference) | — | $25–30 | — |

Two teaching moments hiding in the table: (1) the 6–100x price wedge is real and visible in your own terminal; (2) **"cheap" can have a data cost** — DeepSeek's first-party API trains on your data; Western hosts of the same weights charge ~2x for privacy. Same model, different deployment, different risk. *That's* why deployment is a first-class decision.

**✅ Lab 2 checkpoint:** one script, five providers; you've personally measured the price/latency wedge.

---

## Lab 3 — The Agentic Harness Layer (15 min in-session)
### Goal: same broken repo, three harnesses; prove harness and model are separate decisions.

> **Where the folders come from:** `run-zcode`, `run-droid`, and `run-local` are the three copies of the demo repo you created in **Lab 0, step 0.5**. They live in `~/hack-session/`. If they're missing, run:
> `cd ~/hack-session && for h in zcode droid local; do cp -r demo-repo run-$h; done`

The task, verbatim, every time (it's in the repo README):

> "The test suite is failing. Find the bug(s) in the monthly report logic, fix them, and run the tests to verify. Do not change the tests."

**Run A — ZCode + GLM-5.2 (6 min).**
1. Open ZCode → open `~/hack-session/run-zcode` as a workspace.
2. Start in **Confirm Before Changes** mode (never demo full-auto to a room).
3. Create a Goal: `/goal` + the task prompt.
4. Narrate the loop as it happens: plan → read `report.py` → edit → run `pytest` → verify. Show the Git review pane before approving.
5. If your phone is set up: send a follow-up instruction from Telegram mid-run. Reliable crowd-pleaser.
6. One honest sentence for the room: the GLM-5.2 *weights* are MIT and public; the ZCode *harness* is closed-source and its orchestration runs through Z.ai — a governance distinction enterprises must price in.

**Run B — Droid, BYOK (4 min).**
1. `cd ~/hack-session/run-droid && droid`
2. Give the identical prompt. Let it work.
3. The point to hammer: Droid is **provider-agnostic**. Open its model settings and show that the *same harness* can be backed by Anthropic, OpenAI, or an open model behind any compatible endpoint. Harness ≠ model.

**Run C — The zero-egress loop (5 min). The capstone.**
Point a harness at the **LM Studio server from Lab 1**:

```bash
source ~/hack-session/.venv/bin/activate && cd ~/hack-session/run-local
export OPENAI_API_BASE=http://localhost:1234/v1
export OPENAI_API_KEY=local
aider --model openai/qwen/qwen3.6-35b-a3b --no-show-model-warnings \
      expense_tracker/report.py tests/test_report.py
# then paste the task prompt at the aider chat
```

(The `openai/` prefix tells Aider to use the OpenAI-compatible protocol against `OPENAI_API_BASE`; everything after it — `qwen/qwen3.6-35b-a3b` — must match the model ID shown on LM Studio's server page exactly.)

(If Droid's BYOK accepts a custom base URL, doing this in Droid is even stronger — same harness as Run B, now with zero egress.)

While the local model works, deliver the line: **"Wi-Fi off. Every token generated by this laptop. This is Airbnb's Chesky defending Qwen to Congress — 'an open-source model does not have access to data' — running live on a machine you own."**

Expectation-setting: the 35B local model may need a nudge or a retry where GLM-5.2 one-shots it. That gap *is the lesson* — capability tiering is real, which is exactly why you route per workload instead of picking one answer.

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
