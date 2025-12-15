import os
from dotenv import load_dotenv
# 引用优化后的 graph
from graph_opt import app

load_dotenv()

def main():
    print("🚀 工业 RAG [优化版] 已启动 (含 Rerank 重排序)...")
    while True:
        q = input("\n请提问 (q退出): ")
        if q == 'q': break

        res = app.invoke({"question": q, "context": [], "answer": ""})
        print("\n💡 回答：")
        print("-" * 50)
        print(res["answer"])
        print("-" * 50)

if __name__ == "__main__":
    main()