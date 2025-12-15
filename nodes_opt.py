import os
import torch
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder  # 引入重排序模型
from state import RagState

load_dotenv()

# === 全局初始化 ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DB_PATH = "./chroma_db_opt"  # 指向新的库

print("⚙️ [系统] 正在加载模型 (Embedding + Reranker)...")

# 1. Embedding (用于粗排)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': DEVICE}
)

# 2. 向量数据库
vector_store = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
# 策略：先召回 10 个 (k=10)，也就是“广撒网”，防止漏掉被截断的片段
retriever = vector_store.as_retriever(search_kwargs={"k": 10})

# 3. Reranker (用于精排) - 这是解决“找不到”和“乱回答”的关键
# BGE-Reranker 是目前中文效果最好的开源 Reranker 之一
print("   ---> 加载 Reranker 模型 (第一次运行会下载)...")
reranker = CrossEncoder('BAAI/bge-reranker-base', device=DEVICE)

# 4. DeepSeek
llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0.1,  # 工业场景温度调低，越严谨越好
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base="https://api.deepseek.com"
)


# === 节点逻辑 ===

def retrieve_node(state: RagState):
    question = state["question"]
    print(f"🔎 [检索] 粗排召回 (Top 10): {question}")

    # A. 粗排 (Vector Search)
    try:
        initial_docs = retriever.invoke(question)
    except Exception as e:
        print(f"❌ 检索失败: {e}")
        return {"context": []}

    if not initial_docs:
        print("   ---> 未找到任何文档")
        return {"context": []}

    # B. 精排 (Rerank)
    print("   ⚖️ [精排] Reranker 正在打分筛选 (Top 3)...")

    # 构造配对 [("问题", "文档1"), ("问题", "文档2")...]
    pairs = [[question, doc.page_content] for doc in initial_docs]

    # 打分
    scores = reranker.predict(pairs)

    # 组合 (文档, 分数)
    scored_docs = list(zip(initial_docs, scores))

    # 按分数从高到低排序，取前 3 个
    scored_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)[:3]

    # 提取最终结果
    final_context = []
    for doc, score in scored_docs:
        source = doc.metadata.get("source", "未知")
        # 如果分数太低 (比如 < -5)，说明其实都不相关，可以过滤掉(这里先不做强过滤)
        print(f"   ---> [得分 {score:.4f}] 来源: {source}")
        # 拼接内容和来源，让 LLM 知道出处
        final_context.append(f"【出处: {source}】\n{doc.page_content}")

    return {"context": final_context}


def generate_node(state: RagState):
    print("✍️ [生成] DeepSeek 正在思考...")
    question = state["question"]
    context_list = state["context"]

    if not context_list:
        return {"answer": "抱歉，知识库中未找到相关内容，无法回答。"}

    context_str = "\n\n".join(context_list)

    prompt = f"""
    你是一个工业机器人技术专家。请根据下面的【参考资料】回答【用户问题】。

    【用户问题】：
    {question}

    【参考资料】：
    {context_str}

    【回答要求】：
    1. **引用来源**：如果可能，请在回答中指明信息来自哪一页（参考资料里有）。
    2. **解决截断**：如果资料里有多个片段，请综合它们的信息，不要只看一段。
    3. **格式**：如果是步骤，请使用 1. 2. 3. 列出。
    4. **严谨**：不知道就说不知道，不要编造。
    """

    try:
        response = llm.invoke(prompt)
        return {"answer": response.content}
    except Exception as e:
        return {"answer": f"生成出错: {e}"}