"""One OpenAI client, five providers, one prompt — the deployment spectrum in 40 lines."""
import os, time
from openai import OpenAI

PROVIDERS = {
    "local-lmstudio": dict(
        base_url="http://localhost:1234/v1", api_key="not-needed",
        model="qwen3-coder-30b"),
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
