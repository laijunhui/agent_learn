import asyncio
import sys
import os
import time
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


loader =  WebBaseLoader(
    web_paths=(
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    ),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

docs = text_splitter.split_documents(documents)
print(f"总共 {len(docs)} 个文本块")

from app.agents.model.model_clients import default_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings
from pymilvus import connections, MilvusClient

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

# 初始化本地 Ollama Embedding 模型
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",  # 你拉取的模型名
    base_url="http://localhost:11434"  # 默认地址，可不写
)
print("Ollama Embeddings 初始化成功")
print("正在将文档存储到 Milvus 中, sample doc ", docs[0])
# vector_store = Milvus.from_documents(
#     documents=docs[:10],  # 只写入前10个文档测试
#     embedding=embeddings,
#     collection_name="rag_test_collections",  # 集合名
#     connection_args={"host": "localhost", "port": "19530"},
#     drop_old=True,
# )
vector_store = Milvus(
    embedding_function=embeddings,
    collection_name="rag_test_collections",  # 已有集合名
    connection_args={"host": "localhost", "port": "19530"},
    builtin_function=BM25BuiltInFunction(),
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

query = "What is self-reflection of an AI Agent?"
res_docs = vector_store.similarity_search(query, k=1)
if res_docs:
    print(f"检索到的最相关文档内容：{res_docs[0].page_content}")


PROMPT_TEMPLATE = """
Human: You are an AI assistant, and provides answers to questions by using fact based and statistical information when possible.
Use the following pieces of information to provide a concise answer to the question enclosed in <question> tags.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
<context>
{context}
</context>

<question>
{question}
</question>

The response should be specific and use statistics or numbers when possible.

Assistant:"""


prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])


def hybrid_retriever(query: str, k: int = 2):
    """使用 Milvus 混合搜索 (RRF) 直接检索文档"""
    return vector_store.similarity_search(
        query=query,
        k=k,
        ranker_type="rrf",
        ranker_params={"k": 60},
    )


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def retriever_func(query: str):
    """自定义检索函数"""
    docs = hybrid_retriever(query, k=2)
    return docs

rag_chain = (
    {"context": RunnableLambda(retriever_func) | RunnableLambda(format_docs), "question": RunnablePassthrough()}
    | prompt
    | default_model
    | StrOutputParser()
)

print("RAG Chain Response:", end=" ", flush=True)
for chunk in rag_chain.stream(query):
    print(chunk, end="", flush=True)
print()  # 换行