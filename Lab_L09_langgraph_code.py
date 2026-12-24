# Lab L9 - LangGraph 1.x (tested: langgraph 1.3). Nodes are plain functions, so no LLM is needed.
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

# 1. state + nodes + edges
class State(TypedDict):
    question: str
    draft: str
    tries: int
    log: Annotated[list, operator.add]          # reducer: lists are appended, not replaced

def write(s):  return {"draft": f"draft v{s['tries']+1}", "tries": s["tries"] + 1, "log": ["write"]}
def review(s): return {"log": ["review"]}
def good_enough(s): return "done" if s["tries"] >= 3 else "retry"     # 2. conditional edge

g = StateGraph(State)
g.add_node("write", write); g.add_node("review", review)
g.add_edge(START, "write"); g.add_edge("write", "review")
g.add_conditional_edges("review", good_enough, {"retry": "write", "done": END})
app = g.compile()
out = app.invoke({"question": "Explain RAG", "draft": "", "tries": 0, "log": []})
print("1-2) final:", out["draft"], "| path:", " -> ".join(out["log"]))

# 3. see the graph as Mermaid text (paste into a Mermaid renderer)
print("3) mermaid first lines:", app.get_graph().draw_mermaid().splitlines()[1:3])

# 4. streaming node-by-node updates
print("4) stream:", [list(u.keys())[0] for u in app.stream({"question": "q", "draft": "", "tries": 1, "log": []},
                                                            stream_mode="updates")])

# 5. memory with a checkpointer: same thread_id = same conversation
class Chat(TypedDict):
    turns: Annotated[list, operator.add]
c = StateGraph(Chat)
c.add_node("bot", lambda s: {"turns": [f"bot saw {len(s['turns'])} turns"]})
c.add_edge(START, "bot"); c.add_edge("bot", END)
chat = c.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "ana"}}
chat.invoke({"turns": ["hi"]}, cfg); r = chat.invoke({"turns": ["again"]}, cfg)
print("5) thread memory:", r["turns"])
print("   other thread:", chat.invoke({"turns": ["hi"]}, {"configurable": {"thread_id": "bo"}})["turns"])

# 6. human approval with interrupt() + resume with Command
class Pay(TypedDict):
    amount: int
    status: str
def approve(s):
    if s["amount"] > 100:
        ok = interrupt({"question": f"Approve ${s['amount']}?"})   # pauses the graph
        if not ok: return {"status": "rejected by human"}
    return {"status": "paid"}
p = StateGraph(Pay); p.add_node("approve", approve)
p.add_edge(START, "approve"); p.add_edge("approve", END)
pay = p.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t1"}}
first = pay.invoke({"amount": 250, "status": ""}, cfg)
print("6) paused with:", first["__interrupt__"][0].value)
print("   resumed:", pay.invoke(Command(resume=False), cfg)["status"])
print("   small payment:", pay.invoke({"amount": 20, "status": ""}, {"configurable": {"thread_id": "t2"}})["status"])

# 7. a tiny supervisor routing to specialist nodes
class Team(TypedDict):
    task: str
    result: str
def supervisor(s): return "coder" if "code" in s["task"] else "writer"
t = StateGraph(Team)
t.add_node("coder", lambda s: {"result": "coder: wrote a function"})
t.add_node("writer", lambda s: {"result": "writer: wrote a summary"})
t.add_conditional_edges(START, supervisor, ["coder", "writer"])
t.add_edge("coder", END); t.add_edge("writer", END)
team = t.compile()
for task in ["code a sorter", "summarize lecture"]:
    print("7)", task, "->", team.invoke({"task": task, "result": ""})["result"])

# 8. Spot the Bug: a loop with no exit hits the recursion limit
from langgraph.errors import GraphRecursionError
loop = StateGraph(State); loop.add_node("write", write)
loop.add_edge(START, "write"); loop.add_edge("write", "write")
try:
    loop.compile().invoke({"question": "", "draft": "", "tries": 0, "log": []}, {"recursion_limit": 5})
except GraphRecursionError:
    print("8) GraphRecursionError: add an exit condition (like good_enough) or a step budget")
