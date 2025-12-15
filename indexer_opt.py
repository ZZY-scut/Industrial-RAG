import os
import torch
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm

# === ⚙️ 配置区域 ===
DATA_PATH = "./data_sample"  # 请确保这里放了3-5个测试文件
DB_PATH = "./chroma_db_opt"  # 新的优化版数据库路径


# =================

def create_opt_db():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 [优化版] 运行设备: {device.upper()}")

    # 1. 加载 Embedding (还是用那个懂中文的)
    print("🧠 [1/3] 加载 Embedding 模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={'device': device}
    )

    # 2. 优化切分策略 (关键！)
    print("✂️ [2/3] 使用中文优化策略切分文档...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,  # 每个块约300-400个汉字，覆盖完整段落
        chunk_overlap=150,  # 重叠部分很大，防止“答案截断”
        separators=["\n\n", "\n", "。", "；", "！", "？", "，"],  # 优先在句号处断开
        keep_separator=True
    )

    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    files = [f for f in os.listdir(DATA_PATH) if f.endswith('.pdf')]
    print(f"📚 准备处理 {len(files)} 个文件...")

    for file in files:
        path = os.path.join(DATA_PATH, file)
        try:
            loader = PyMuPDFLoader(path)
            docs = loader.load()

            # 在元数据里加页码，方便溯源
            for doc in docs:
                source_file = os.path.basename(doc.metadata.get("source", ""))
                page_num = doc.metadata.get("page", 0) + 1
                doc.metadata["source"] = f"{source_file} (第{page_num}页)"

            chunks = text_splitter.split_documents(docs)

            # 分批写入
            batch_size = 50
            for i in tqdm(range(0, len(chunks), batch_size), desc=f"Writing {file}"):
                vector_store.add_documents(chunks[i:i + batch_size])

        except Exception as e:
            print(f"❌ 错误: {e}")

    print(f"\n✅ 优化版数据库已构建: {DB_PATH}")


if __name__ == "__main__":
    create_opt_db()