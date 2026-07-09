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
