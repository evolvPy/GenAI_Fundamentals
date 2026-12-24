# Lab L10 - Serving: FastAPI + MCP Python SDK v2 (tested: fastapi 0.168, mcp 2.3)
# NOTE: in MCP SDK 2.x, FastMCP was renamed MCPServer, and fields are snake_case (input_schema, not inputSchema).
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

# ---------- Part A: a FastAPI endpoint for your AI app ----------
app = FastAPI(title="Study Helper")
class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
class Reply(BaseModel):
    answer: str
    sources: list[str]
def fake_rag(q): return Reply(answer=f"Answer to: {q}", sources=["handbook.pdf#p4"])
@app.get("/health")
def health(): return {"status": "ok"}
@app.post("/ask", response_model=Reply)
def ask(body: Ask):
    if "password" in body.question.lower(): raise HTTPException(400, "Can't help with that")
    return fake_rag(body.question)

http = TestClient(app)
print("1) GET /health ->", http.get("/health").json())
print("2) POST /ask ->", http.post("/ask", json={"question": "When is the exam?"}).json())
r = http.post("/ask", json={"question": "hi"})
print("3) validation:", r.status_code, r.json()["detail"][0]["msg"])
print("4) guardrail:", http.post("/ask", json={"question": "what's the admin password"}).json())
print("5) OpenAPI paths:", list(app.openapi()["paths"]))
# Run for real:  uvicorn this_file:app --reload   (then open /docs)

# ---------- Part B: an MCP server and client (in-process for testing) ----------
from mcp import Client
from mcp.server.mcpserver import MCPServer
mcp = MCPServer("campus")

@mcp.tool()
def library_hours(day: str) -> str:
    """Opening hours of the library for a weekday or weekend."""
    return "8am-10pm" if day.lower() not in ("saturday", "sunday") else "10am-6pm"

@mcp.resource("campus://rules")
def rules() -> str:
    """Campus rules document."""
    return "Laptops: 7-day loan. Quiet floors: 3 and 4."

@mcp.prompt()
def explain(topic: str) -> str:
    """A reusable prompt template."""
    return f"Explain {topic} to a first-year student in 3 sentences."

async def main():
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print("6) tools:", [(t.name, list(t.input_schema["properties"])) for t in tools.tools])
        res = await client.call_tool("library_hours", {"day": "Sunday"})
        print("7) call_tool ->", res.content[0].text)
        doc = await client.read_resource("campus://rules")
        print("8) resource ->", doc.contents[0].text)
        pr = await client.get_prompt("explain", {"topic": "embeddings"})
        print("9) prompt ->", pr.messages[0].content.text)
asyncio.run(main())
# Run for real:  mcp.run(transport="stdio")  or  mcp.run(transport="streamable-http", port=9000)
