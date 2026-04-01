from pymilvus import connections, MilvusClient
from langchain_ollama import OllamaEmbeddings
from langchain_milvus import Milvus
from langchain_core.documents import Document
from langchain_milvus.function import TextEmbeddingBuiltInFunction, BM25BuiltInFunction
from langchain_classic.retrievers import EnsembleRetriever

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

# 测试：生成向量
text = "这是一段要嵌入的文本"
vector = embeddings.embed_query(text)

# 查看结果
print("向量长度（维度）:", len(vector))
print("向量前5个值:", vector[:5])


# ----------------------
# 2. 准备测试文档
# ----------------------
docs = [
    Document(page_content="Milvus 是一款高性能开源向量数据库，用于 AI 应用", metadata={"source": "milvus"}),
    Document(page_content="BM25 是经典的全文检索算法，适合关键词匹配", metadata={"source": "bm25"}),
    Document(page_content="混合检索 = 向量检索 + BM25 全文检索，效果最好", metadata={"source": "hybrid"}),
    Document(page_content="LangChain 可以快速构建 RAG 应用", metadata={"source": "langchain"}),
]


# ----------------------
# 3. 连接 Milvus 并写入数据
# ----------------------
vector_store = Milvus.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="my_demo_collection",  # 集合名
    connection_args={"host": "localhost", "port": "19530"},
    drop_old=True,
)

# ----------------------
# 4. 相似度搜索（最常用）
# ----------------------
query = "什么是向量数据库？"
retrieved_docs = vector_store.similarity_search(query, k=2)

print("===== 搜索结果 =====")
for doc in retrieved_docs:
    print(f"内容：{doc.page_content}")
    print(f"元数据：{doc.metadata}\n")


# ----------------------
# 5. 带元数据过滤搜索
# ----------------------
print("===== 过滤搜索 =====")
filtered_docs = vector_store.similarity_search(
    query,
    k=2,
    expr="source == 'milvus'"  # 只搜 source=milvus 的数据
)
for doc in filtered_docs:
    print(doc.page_content)



# ======================
# 3. 初始化 Milvus（BM25 混合检索模式）
# ======================
bm25_func = BM25BuiltInFunction(
    input_field_names="text",
    output_field_names="sparse",
)

vector_store_hybrid = Milvus.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="hybrid_demo",
    connection_args={"host": "localhost", "port": "19530"},
    drop_old=True,
    builtin_function=[bm25_func],  # 使用 BM25 内置函数
)


results = vector_store_hybrid.similarity_search(
    query="什么是混合检索？",
    k=2,
    ranker_type="weighted",
    ranker_params={"weights": [0.7, 0.3]},
)

print("==== BM25 + 向量 混合检索结果 weighted =====")
for idx, res in enumerate(results):
    print(f"{idx+1}. {res.page_content}")


results = vector_store_hybrid.similarity_search(
    query="什么是混合检索？",
    k=2,
    ranker_type="rrf",
    ranker_params={"k": 60},
)

print("==== BM25 + 向量 混合检索结果 rrf =====")
for idx, res in enumerate(results):
    print(f"{idx+1}. {res.page_content}")

