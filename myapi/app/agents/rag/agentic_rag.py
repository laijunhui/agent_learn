import asyncio
import time
from typing import Literal

from pydantic import BaseModel, Field
from pymilvus import connections, MilvusClient
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.tools import create_retriever_tool
from langchain_milvus import Milvus
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.agents.model.model_clients import get_model
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition



# Load blog posts about AI topics
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

loader =  WebBaseLoader(web_paths=urls,)
doc_list = loader.load()
print(f"总共加载了 {len(doc_list)} 个文档")

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1000, chunk_overlap=200
)
docs = text_splitter.split_documents(doc_list)
print(f"总共切分了 {len(docs)} 个文本块")


# 初始化本地 Ollama Embedding 模型
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",  # 你拉取的模型名
    base_url="http://localhost:11434"  # 默认地址，可不写
)
print("Ollama Embeddings 初始化成功")

# ======================
# 修复: 手动注册 MilvusClient 连接到旧 ORM 连接管理器
# ======================
def _register_milvus_connection(host: str, port: str):
    """解决 langchain_milvus 与 pymilvus 新版 MilvusClient 的兼容性问题"""
    client = MilvusClient(host=host, port=port)
    alias = client._using
    conn_handler = client._get_connection()
    connections._alias_handlers[alias] = conn_handler
    connections._alias_config[alias] = {'address': f'{host}:{port}', 'timeout': None}


# 注册连接（修复兼容性问题）
_register_milvus_connection("localhost", "19530")


vector_store = Milvus(
    embedding_function=embeddings,
    collection_name="agentic_rag_test",  # 已有集合名
    connection_args={"host": "localhost", "port": "19530"}
)

async def async_add_docs(docs):
    """异步添加文档到 Milvus，信号量限制并发数"""

    sem = asyncio.Semaphore(20)  # 最多20个并发

    async def add_one(doc):
        async with sem:  # 在这里等待，确保并发限制生效
            return await vector_store.aadd_documents([doc])

    start_time = time.time()
    tasks = [add_one(doc) for doc in docs]
    await asyncio.gather(*tasks)
    end_time = time.time()
    print(f"异步添加文档完成，耗时 {end_time - start_time:.2f} 秒")


# loop = asyncio.new_event_loop()
# asyncio.set_event_loop(loop)
# loop.run_until_complete(async_add_docs(docs))
# print(f"完成异步添加文档到 Milvus，共 {len(docs)} 个文档")



# Create retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Create retriever tool
retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_blog_posts",
    "Search and return information about AI agents, prompt engineering, and adversarial attacks on LLMs from Lilian Weng's blog posts.",
)

# Test the retriever tool
print("test retriever: ", retriever_tool.invoke({"query": "What is Tree of Thought strategy?"})[:1000])

llm = get_model(extra_body={"reasoning": {"effort": "none"}, "reasoning_split": False, "enable_thinking": False})

def generate_query_or_respond(state: MessagesState):
    """
    Decide whether to retrieve information or respond directly.

    Args:
        state: Current graph state with messages

    Returns:
        Updated state with the model's response
    """
    response = llm.bind_tools([retriever_tool]).invoke(state["messages"])
    return {"messages": [response]}

class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


def grade_documents(state: MessagesState) -> Literal["generate", "rewrite"]:
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state: Current graph state with messages

    Returns:
        Decision to generate answer or rewrite question
    """
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")

    # Get the question and retrieved documents
    question = state["messages"][0].content
    docs = state["messages"][-1].content

    # Grade prompt
    grade_prompt = f"""You are a grader assessing relevance of a retrieved document to a user question.

    Retrieved document:
    {docs}

    User question:
    {question}

    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
    Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question."""

   
    # Create structured LLM grader
    # 使用 reasoning_split=True 时，直接调用 llm 然后手动解析
    response = llm.invoke([{"role": "user", "content": grade_prompt}])
    content = response.content

    # 切割 <sep_token/> 或类似分隔符后的实际回答
    # MiniMax reasoning_split 会在 <sep_token/> 后输出最终回答
    if "<sep_token/>" in content:
        actual_response = content.split("<sep_token/>")[-1].strip()
    elif "</think>" in content:
        actual_response = content.split("</think>")[-1].strip()
    else:
        actual_response = content.strip()

    # 从回答中提取 'yes' 或 'no'
    score_lower = actual_response.lower()
    if "yes" in score_lower:
        score = "yes"
    elif "no" in score_lower:
        score = "no"
    else:
        score = actual_response.strip()

    if score == "yes":
        print("---DECISION: DOCS RELEVANT---")
        return "generate"
    else:
        print("---DECISION: DOCS NOT RELEVANT---")
        return "rewrite"

def rewrite_question(state: MessagesState):
    """
    Transform the query to produce a better question.

    Args:
        state: Current graph state with messages

    Returns:
        Updated state with rewritten question
    """
    print("---TRANSFORM QUERY---")

    question = state["messages"][0].content

    rewrite_prompt = f"""You are an expert at query expansion and transformation.
    
    Look at the input question and try to reason about the underlying semantic intent / meaning.
    
    Here is the initial question:
    {question}
    
    Formulate an improved question that will retrieve better documents from a vector database:"""

    response = llm.invoke([{"role": "user", "content": rewrite_prompt}])

    return {"messages": [{"role": "user", "content": response.content}]}


def generate(state: MessagesState):
    """
    Generate answer based on retrieved documents.

    Args:
        state: Current graph state with messages

    Returns:
        Updated state with generated answer
    """
    print("---GENERATE ANSWER---")

    question = state["messages"][0].content
    docs = state["messages"][-1].content

    # RAG generation prompt
    rag_prompt = f"""You are an assistant for question-answering tasks.
    
    Use the following pieces of retrieved context to answer the question.
    
    If you don't know the answer, just say that you don't know.
    
    Use three sentences maximum and keep the answer concise.
    
    Question: {question}
    
    Context: {docs}
    
    Answer:"""

    response = llm.invoke([{"role": "user", "content": rag_prompt}])

    return {"messages": [response]}



# Create the graph
workflow = StateGraph(MessagesState)

# Add nodes
workflow.add_node("generate_query_or_respond", generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retriever_tool]))
workflow.add_node("rewrite", rewrite_question)
workflow.add_node("generate", generate)

# Add edges
workflow.add_edge(START, "generate_query_or_respond")

# Conditional edge: decide whether to retrieve or end
workflow.add_conditional_edges(
    "generate_query_or_respond",
    tools_condition,
    {
        "tools": "retrieve",  # If tool call, go to retrieve
        END: END,  # If no tool call, end (direct response)
    },
)

# Conditional edge: grade documents
workflow.add_conditional_edges(
    "retrieve",
    grade_documents,
    {
        "generate": "generate",  # If relevant, generate answer
        "rewrite": "rewrite",  # If not relevant, rewrite question
    },
)

# After rewriting, try to generate query again
workflow.add_edge("rewrite", "generate_query_or_respond")

# After generating answer, end
workflow.add_edge("generate", END)

# Compile the graph
graph = workflow.compile()



from IPython.display import Image, display

# Visualize the graph
display(Image(graph.get_graph().draw_mermaid_png()))


inputs = {"messages": [{"role": "user", "content": "Hello! How are you?"}]}

print("=" * 50)
print("Test 1: Simple greeting")
print("=" * 50)

for output in graph.stream(inputs):
    for key, value in output.items():
        print(f"Node '{key}':")
        if "messages" in value:
            value["messages"][-1].pretty_print()
    print("\n")


inputs = {
    "messages": [
        {
            "role": "user",
            "content": "What are the main components and building blocks of an AI agent system?",
        }
    ]
}

print("=" * 50)
print("Test 2: Question requiring retrieval")
print("=" * 50)

for output in graph.stream(inputs):
    for key, value in output.items():
        print(f"Node '{key}':")
        if "messages" in value:
            print(value["messages"][-1])
    print("-" * 50)

inputs = {
    "messages": [
        {
            "role": "user",
            "content": "How do we defend against potential risks in AI systems?",
        }
    ]
}

print("=" * 50)
print("Test 3: Question that might need rewriting")
print("=" * 50)

for output in graph.stream(inputs):
    for key, value in output.items():
        print(f"Node '{key}':")
        if "messages" in value:
            print(value["messages"][-1])
    print("-" * 50)