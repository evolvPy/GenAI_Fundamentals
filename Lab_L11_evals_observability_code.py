# Lab L11 - Testing, evaluating and tracing AI code (tested: pytest-style, standard library + numpy)
# Libraries for the real thing: pytest, ragas / deepeval (eval metrics), langfuse or OpenTelemetry (tracing).
import time, json, functools, statistics, re

# 1. unit tests for deterministic parts (run with: pytest this_file.py)
def chunk(text, size):
    return [text[i:i+size] for i in range(0, len(text), size)]
def test_chunk_covers_text():
    t = "abcdefghij"; assert "".join(chunk(t, 3)) == t
def test_chunk_sizes():
    assert all(len(c) <= 4 for c in chunk("x" * 10, 4))
for t in (test_chunk_covers_text, test_chunk_sizes): t()
print("1) unit tests passed")

# 2. a golden eval set + metrics for non-deterministic parts
golden = [{"q": "How long is the laptop loan?", "expected": "7 days", "ctx_ids": ["d0"]},
          {"q": "Where are exams held?", "expected": "main hall", "ctx_ids": ["d2"]},
          {"q": "What is the late penalty?", "expected": "10 percent", "ctx_ids": ["d3"]}]
system = {"How long is the laptop loan?": ("Loans last 7 days.", ["d0", "d1"]),
          "Where are exams held?": ("In the gym.", ["d4", "d2"]),
          "What is the late penalty?": ("10 percent per day.", ["d3"])}
def contains(ans, exp): return exp.lower() in ans.lower()
def recall_at_k(got, want, k=2): return len(set(got[:k]) & set(want)) / len(want)
rows = []
for g in golden:
    ans, ids = system[g["q"]]
    rows.append({"q": g["q"], "correct": contains(ans, g["expected"]), "recall@2": recall_at_k(ids, g["ctx_ids"])})
print("2) per-question:", [(r["correct"], r["recall@2"]) for r in rows])
print(f"   accuracy {statistics.mean(r['correct'] for r in rows):.0%}, recall@2 {statistics.mean(r['recall@2'] for r in rows):.0%}")
print("   diagnosis: Q2 retrieved the right doc but answered wrong -> generation problem, not retrieval")

# 3. LLM-as-judge needs a rubric + checking the judge (here: a stand-in judge)
def judge(answer, expected):          # real: an LLM with a 1-5 rubric; calibrate against human labels
    return 5 if contains(answer, expected) else 1
human = [5, 1, 5]; model_j = [judge(system[g["q"]][0], g["expected"]) for g in golden]
print("3) judge vs human agreement:", sum(a == b for a, b in zip(human, model_j)), "/", len(human))

# 4. tracing: a decorator that records name, inputs, latency and errors as spans
TRACE = []
def traced(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        t0 = time.perf_counter(); err = None
        try: return fn(*a, **k)
        except Exception as e: err = repr(e); raise
        finally: TRACE.append({"span": fn.__name__, "ms": round((time.perf_counter()-t0)*1000, 1), "error": err})
    return wrap
@traced
def retrieve(q): time.sleep(0.02); return ["d0"]
@traced
def generate(q, docs): time.sleep(0.05); return "7 days"
@traced
def answer(q): return generate(q, retrieve(q))
answer("laptop loan?")
print("4) trace:", json.dumps(TRACE))

# 5. redact before you log (logs are a data-leak path)
def redact(s): return re.sub(r"[\w.+-]+@[\w-]+\.\w+", "<EMAIL>", s)
print("5) log line:", redact("user ana@uni.edu asked about grades"))

# 6. regression gate for CI: fail the build if quality drops
baseline, current = 0.90, statistics.mean(r["correct"] for r in rows)
print(f"6) CI gate: current {current:.2f} vs baseline {baseline:.2f} ->", "FAIL" if current < baseline - 0.05 else "PASS")
