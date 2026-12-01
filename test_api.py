import os
from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

print("system OPENAI_API_KEY already set:", "OPENAI_API_KEY" in os.environ)

vals = dotenv_values("pandp/.env")
k = vals.get("OPENAI_API_KEY")
if k is None:
    print(".env: no OPENAI_API_KEY found")
else:
    print(".env key: length", len(k), "| starts", k[:4], "| ends", k[-2:],
          "| has spaces/quotes:", k != k.strip() or '"' in k or "'" in k)
print(".env base url:", vals.get("OPENAI_BASE_URL"))

load_dotenv("pandp/.env", override=True)
c = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_BASE_URL"])
print([m.id for m in c.models.list().data])