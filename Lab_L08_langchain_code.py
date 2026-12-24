# Lab L8 - LangChain 1.x (tested: langchain 1.7, langchain-core 1.9, langchain-text-splitters)
# Fake chat models stand in for a real LLM so this runs without a key.
# Real model (after the "Connect to an LLM" block):  from langchain.chat_models import init_chat_model
#                                                     llm = init_chat_model("anthropic:<model-name>")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel, FakeMessagesListChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

# 1. prompt template -> model -> parser, joined with | (LCEL)
prompt = ChatPromptTemplate.from_messages([("system", "You explain {topic} to beginners."), ("human", "{q}")])
print("1) rendered:", [m.content for m in prompt.invoke({"topic": "AI", "q": "What is RAG?"}).to_messages()])
llm = GenericFakeChatModel(messages=iter(["RAG = retrieve, then generate.", "Agents loop: think, act, observe."]))
chain = prompt | llm | StrOutputParser()
print("2) chain:", chain.invoke({"topic": "AI", "q": "What is RAG?"}))

# 3. runnables compose: parallel branches and plain functions
count = RunnableLambda(lambda s: len(s.split()))
both = RunnableParallel(text=RunnablePassthrough(), words=count)
print("3) parallel:", both.invoke("agents use tools"))

# 4. streaming (the fake model streams word by word)
llm2 = GenericFakeChatModel(messages=iter(["Tokens arrive one by one"]))
print("4) stream:", [c.content for c in llm2.stream("hi")])

# 5. text splitters (Module 18)
text = "RAG has two steps. First retrieve. Then generate.\n\nChunking matters. Overlap keeps context."
chunks = RecursiveCharacterTextSplitter(chunk_size=40, chunk_overlap=10).split_text(text)
print("5) chunks:", chunks)

# 6. vector store + retriever (fake embeddings: deterministic, not semantic)
store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
store.add_documents([Document(page_content=c, metadata={"i": i}) for i, c in enumerate(chunks)])
retriever = store.as_retriever(search_kwargs={"k": 2})
print("6) retrieved", len(retriever.invoke("what is chunking?")), "docs")

# 7. a RAG chain: retriever fills {context}
rag_prompt = ChatPromptTemplate.from_template("Answer from context only.\nContext: {context}\nQ: {q}")
fmt = RunnableLambda(lambda docs: " | ".join(d.page_content for d in docs))
rag = {"context": retriever | fmt, "q": RunnablePassthrough()} | rag_prompt
print("7) RAG prompt starts:", rag.invoke("what is chunking?").to_messages()[0].content[:60], "...")

# 8. tools: a decorated function gets a JSON schema from its signature + docstring
@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
print("8) tool schema:", add.name, add.args, "->", add.invoke({"a": 2, "b": 3}))

# 9. an agent with create_agent (scripted fake model: first asks for the tool, then answers)
from langchain.agents import create_agent
class ToolFake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kw): return self
fake = ToolFake(responses=[AIMessage(content="", tool_calls=[{"name": "add", "args": {"a": 18, "b": 24}, "id": "c1"}]),
                           AIMessage(content="18 + 24 = 42")])
agent = create_agent(fake, tools=[add], system_prompt="Use tools for math.")
out = agent.invoke({"messages": [HumanMessage("What is 18 + 24?")]})
print("9) agent trace:", [type(m).__name__ for m in out["messages"]], "->", out["messages"][-1].content)

# 10. structured output contract (the real call: llm.with_structured_output(Answer))
class Answer(BaseModel):
    answer: str
    confidence: float
print("10) schema fields:", list(Answer.model_json_schema()["properties"]))
