#!/usr/bin/env python3
"""
Industrial-RAG Agent 主程序
基于LangGraph的工业文档智能问答系统
"""
import os
import sys
import yaml
import logging
from typing import Dict, Any

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config() -> Dict[str, Any]:
    """加载配置"""
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def initialize_system(config: Dict[str, Any]):
    """初始化系统组件"""
    logger.info("=" * 60)
    logger.info("🚀 Industrial-RAG Agent 启动中...")
    logger.info("=" * 60)
    
    # 1. 加载索引
    logger.info("\n[1/3] 加载索引...")
    from src.indexer import FAISSIndexer, BM25Indexer
    
    index_dir = config['data']['index_dir']
    embedding_config = config['models']['embedding']
    
    faiss_indexer = FAISSIndexer(
        embedding_model_name=embedding_config['name'],  # 现在是本地路径
        index_path=os.path.join(index_dir, 'faiss_index.bin'),
        metadata_path=os.path.join(index_dir, 'faiss_metadata.pkl'),
        device=embedding_config['device']
    )
    
    if not faiss_indexer.load_index():
        logger.error("FAISS索引加载失败，请先运行 build_index.py")
        sys.exit(1)
    
    bm25_indexer = BM25Indexer(
        index_path=os.path.join(index_dir, 'bm25_index.pkl')
    )
    
    if not bm25_indexer.load_index():
        logger.error("BM25索引加载失败，请先运行 build_index.py")
        sys.exit(1)
    
    # 2. 创建搜索工具
    logger.info("\n[2/3] 初始化搜索工具...")
    from src.search_tool import SearchTool
    
    search_config = config['search']
    search_tool = SearchTool(
        faiss_indexer=faiss_indexer,
        bm25_indexer=bm25_indexer,
        keyword_weight=search_config['keyword_weight'],
        semantic_weight=search_config['semantic_weight']
    )
    
    # 3. 加载LLM
    logger.info("\n[3/3] 加载LLM模型...")
    from src.llm_model import create_llm_model
    
    llm = create_llm_model(config)
    
    # 4. 创建Agent
    logger.info("\n创建Agent...")
    from src.graph import IndustrialRAGAgent
    
    agent_config = config['agent']
    agent = IndustrialRAGAgent(
        llm=llm,
        search_tool=search_tool,
        max_iterations=agent_config['max_iterations'],
        min_results_threshold=agent_config['min_results_threshold']
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ 系统初始化完成!")
    logger.info("=" * 60)
    
    return agent


def main():
    """主函数"""
    # 加载配置
    config = load_config()
    
    # 初始化系统
    agent = initialize_system(config)
    
    # 交互式问答
    print("\n" + "=" * 60)
    print("🤖 Industrial-RAG Agent 已就绪")
    print("   支持关键词、语义和混合搜索")
    print("   Agent会自动决定搜索策略和迭代次数")
    print("   输入 'q' 退出")
    print("=" * 60)
    
    while True:
        try:
            question = input("\n📝 请输入问题: ").strip()
            
            if question.lower() == 'q':
                print("\n👋 再见!")
                break
            
            if not question:
                continue
            
            print("\n🔍 正在处理...")
            
            # 流式显示搜索过程
            for event in agent.query_with_stream(question):
                for node_name, state in event.items():
                    if node_name == "execute_search":
                        iterations = state.get("search_iterations", [])
                        if iterations:
                            latest = iterations[-1]
                            print(f"   📌 搜索 {latest['iteration']}: "
                                  f"[{latest['search_type']}] {latest['query'][:30]}... "
                                  f"-> {latest['num_results']} 个结果")
                    elif node_name == "generate_answer":
                        print("\n💡 回答:")
                        print("-" * 50)
                        print(state.get("answer", ""))
                        print("-" * 50)
                        
                        # 显示来源
                        sources = state.get("sources", [])
                        if sources:
                            print("\n📚 来源:")
                            for i, src in enumerate(sources[:3], 1):
                                print(f"   [{i}] {src['filename']} - 第{src['page_number']}页")
            
        except KeyboardInterrupt:
            print("\n\n👋 再见!")
            break
        except Exception as e:
            logger.error(f"处理出错: {e}", exc_info=True)
            print(f"\n❌ 处理出错: {e}")


if __name__ == "__main__":
    main()
