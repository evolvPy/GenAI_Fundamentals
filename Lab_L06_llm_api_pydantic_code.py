# Lab L6 - Calling LLM APIs safely + Pydantic structured outputs (tested: Pydantic 2.13)
# ---- Connect to an LLM (series rule 9) ----
# Prerequisites: Python 3.10+ or Colab; a provider account; an API key stored in Colab Secrets
# or an environment variable (never in code). pip install anthropic openai pydantic
#   import os, anthropic
#   client = anthropic.Anthropic()            # reads ANTHROPIC_API_KEY from the environment
#   msg = client.messages.create(model="<model-name>", max_tokens=300,
#                                messages=[{"role": "user", "content": "Hi"}])
#   print(msg.content[0].text)
# Below, a FakeClient returns canned replies so every step runs without a key.
import json, time, random
from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import Literal

class FakeClient:
    def __init__(self, replies): self.replies = list(replies)
    def create(self, messages, **kw):
        r = self.replies.pop(0)
        if isinstance(r, Exception): raise r
        return {"content": r, "usage": {"input_tokens": sum(len(m["content"].split()) for m in messages),
                                        "output_tokens": len(str(r).split())}}

# 1. messages = a list of roles
messages = [{"role": "system", "content": "You are a study helper."},
            {"role": "user", "content": "Summarize RAG in one line."}]
r = FakeClient(["RAG retrieves documents and puts them in the prompt."]).create(messages)
print("1)", r["content"], "| usage", r["usage"])

# 2. a Pydantic model = the contract for structured output
class Flashcard(BaseModel):
    term: str = Field(min_length=2)
    definition: str
    difficulty: Literal["easy", "medium", "hard"]
    @field_validator("definition")
    @classmethod
    def short(cls, v):
        if len(v.split()) > 25: raise ValueError("definition too long")
        return v
print("2) JSON schema keys:", list(Flashcard.model_json_schema()["properties"]))

# 3. validate model output; on failure, send the error back and retry
replies = ['{"term": "RAG", "definition": "Retrieve then generate", "difficulty": "expert"}',
           '{"term": "RAG", "definition": "Retrieve then generate", "difficulty": "medium"}']
client = FakeClient(replies)
for attempt in (1, 2):
    raw = client.create(messages)["content"]
    try:
        card = Flashcard.model_validate_json(raw); print(f"3) attempt {attempt}: valid ->", card); break
    except ValidationError as e:
        err = e.errors()[0]
        print(f"3) attempt {attempt}: invalid {err['loc']} -> {err['msg']}")
        messages.append({"role": "user", "content": f"Fix this error: {err['msg']}"})

# 4. tool calling: the model asks, YOUR code runs the tool, you send the result back
def get_weather(city: str) -> str: return f"{city}: 21C, sunny"
TOOLS = {"get_weather": get_weather}
client = FakeClient([{"tool": "get_weather", "args": {"city": "Austin"}}, "It's 21C and sunny in Austin."])
reply = client.create([{"role": "user", "content": "Weather in Austin?"}])["content"]
while isinstance(reply, dict):
    result = TOOLS[reply["tool"]](**reply["args"])
    print("4) tool call:", reply, "->", result)
    reply = client.create([{"role": "tool", "content": result}])["content"]
print("   final:", reply)

# 5. retries with exponential backoff + jitter (rate limits, 429s)
class RateLimit(Exception): pass
def call_with_retry(client, msgs, tries=4, base=0.01):
    for i in range(tries):
        try: return client.create(msgs)
        except RateLimit:
            wait = base * 2**i + random.uniform(0, base)
            print(f"5) 429 -> waiting {wait:.3f}s"); time.sleep(wait)
    raise RuntimeError("gave up")
print("   ->", call_with_retry(FakeClient([RateLimit(), RateLimit(), "ok"]), messages)["content"])

# 6. cost estimate from usage (prices are placeholders; check your provider)
PRICE_IN, PRICE_OUT = 3.00, 15.00            # $ per 1M tokens (example)
usage = {"input_tokens": 1200, "output_tokens": 300}
cost = usage["input_tokens"]/1e6*PRICE_IN + usage["output_tokens"]/1e6*PRICE_OUT
print(f"6) cost per call ${cost:.4f}; per 10,000 calls ${cost*10_000:.2f}")

# 7. token counting (tiktoken downloads its vocabulary the first time; works in Colab)
try:
    import tiktoken
    print("7) tokens:", len(tiktoken.get_encoding("o200k_base").encode("Hello students!")))
except Exception:
    print("7) tiktoken vocab not downloadable here; rule of thumb: about 4 characters per English token ->",
          round(len("Hello students!") / 4), "tokens")
