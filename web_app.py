#!/usr/bin/env python3
"""
Industrial-RAG Web应用
基于Gradio的Web界面
"""
import os
import sys
import yaml
import logging
import argparse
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
    logger.info("🚀 Industrial-RAG Web App 启动中...")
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
    parser = argparse.ArgumentParser(description='Industrial-RAG Web App')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='服务器地址')
    parser.add_argument('--port', type=int, default=7860, help='服务器端口')
    parser.add_argument('--share', action='store_true', help='创建公共链接')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config()
    
    # 初始化系统
    agent = initialize_system(config)
    
    # 创建并启动Web界面
    from src.web_interface import create_web_interface
    
    web_interface = create_web_interface(agent)
    
    logger.info(f"\n🌐 启动Web服务: http://{args.host}:{args.port}")
    
    web_interface.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share
    )


if __name__ == "__main__":
    main()
