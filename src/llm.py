"""Groq (OpenAI-compatible) chat client. The key is read from the environment or passed in, never stored."""
import os, time

MODEL = "openai/gpt-oss-120b"

def make_llm(api_key: str | None = None, model: str = MODEL, temperature: float = 0.0):
    from openai import OpenAI
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("No API key. Set GROQ_API_KEY or pass api_key.")
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
    def call(messages):
        for attempt in range(4):
            try:
                r = client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=900)
                return r.choices[0].message.content or ""
            except Exception as e:  # rate limits / transient errors
                time.sleep(2 * (attempt + 1))
        return ""
    return call
