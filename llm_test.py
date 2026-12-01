import os
from dotenv import load_dotenv
load_dotenv("pandp/.env", override=True)
from crewai import LLM

key = os.environ["OPENAI_API_KEY"]; base = os.environ["OPENAI_BASE_URL"]
MODEL_ID = "qwen3.6-35b-a3b"

attempts = {
  "A custom_openai": dict(model=MODEL_ID, custom_openai=True, base_url=base, api_key=key),
  "B provider=openai": dict(model=MODEL_ID, provider="openai", base_url=base, api_key=key),
  "C openai/ prefix + base_url": dict(model="openai/" + MODEL_ID, base_url=base, api_key=key),
}
for name, kw in attempts.items():
    try:
        print(name, "->", LLM(**kw).call("Reply with the single word OK"))
    except Exception as e:
        print(name, "FAILED:", type(e).__name__, str(e)[:150])