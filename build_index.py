#!/usr/bin/env python3
"""
构建索引脚本 - 处理PDF文档并构建FAISS和BM25索引
"""
import os
import sys
import time

# 设置离线模式 - 必须在导入其他模块之前设置
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

import yaml
import logging

# 设置日志 - 同时输出到控制台和文件
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def print_progress(msg: str):
    """打印进度信息（带刷新）"""
    print(msg, flush=True)


def main():
    total_start = time.time()
    
    print_progress("\n" + "=" * 60)
    print_progress("🚀 Industrial-RAG 索引构建工具")
    print_progress("=" * 60)
    
    # 加载配置
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    pdf_dir = config['data']['pdf_dir']
    index_dir = config['data']['index_dir']
    
    print_progress(f"\n📂 PDF目录: {pdf_dir}")
    print_progress(f"📂 索引目录: {index_dir}")
    
    # 确保目录存在
    os.makedirs(index_dir, exist_ok=True)
    
    # ========== 步骤 1: 处理PDF文档 ==========
    print_progress("\n" + "=" * 60)
    print_progress("📄 [1/3] 处理PDF文档...")
    print_progress("=" * 60)
    
    step1_start = time.time()
    
    import pickle
    chunks_cache_path = os.path.join(index_dir, 'chunks_cache.pkl')
    
    # 检查是否有缓存的chunks
    if os.path.exists(chunks_cache_path):
        print_progress(f"  📦 发现缓存文件: {chunks_cache_path}")
        print_progress(f"  ⏩ 跳过PDF处理，直接加载缓存...")
        with open(chunks_cache_path, 'rb') as f:
            chunks = pickle.load(f)
        print_progress(f"  ✅ 从缓存加载了 {len(chunks)} 个文本块")
        step1_time = time.time() - step1_start
    else:
        from src.pdf_processor import PDFProcessor
        
        # 启用 OCR 处理图片型PDF
        use_ocr = config['document'].get('use_ocr', True)
        print_progress(f"  OCR模式: {'启用' if use_ocr else '禁用'}")
        print_progress(f"  分块大小: {config['document'].get('chunk_size', 512)}")
        print_progress(f"  分块重叠: {config['document'].get('chunk_overlap', 128)}")
        
        processor = PDFProcessor(
            use_ocr=use_ocr,
            ocr_batch_size=config['document'].get('ocr_batch_size', 8),
            chunk_size=config['document'].get('chunk_size', 512),
            chunk_overlap=config['document'].get('chunk_overlap', 128)
        )
        
        chunks = processor.process_directory(pdf_dir)
        
        step1_time = time.time() - step1_start
        print_progress(f"\n⏱️  步骤1耗时: {step1_time:.1f}秒 ({step1_time/60:.1f}分钟)")
        print_progress(f"📊 共处理得到 {len(chunks)} 个文本块")
        
        # 保存chunks缓存
        if chunks:
            print_progress(f"  💾 保存chunks缓存到: {chunks_cache_path}")
            with open(chunks_cache_path, 'wb') as f:
                pickle.dump(chunks, f)
    
    if not chunks:
        print_progress("❌ 未提取到任何文本块，请检查PDF文件")
        sys.exit(1)
    
    # ========== 步骤 2: 构建FAISS索引 ==========
    print_progress("\n" + "=" * 60)
    print_progress("🔢 [2/3] 构建FAISS向量索引...")
    print_progress("=" * 60)
    
    step2_start = time.time()
    
    from src.indexer import FAISSIndexer
    
    embedding_config = config['models']['embedding']
    print_progress(f"  Embedding模型: {embedding_config['name'].split('/')[-1]}")
    print_progress(f"  设备: {embedding_config['device']}")
    print_progress(f"  向量维度: {embedding_config.get('dimension', 1024)}")
    
    faiss_indexer = FAISSIndexer(
        embedding_model_name=embedding_config['name'],
        index_path=os.path.join(index_dir, 'faiss_index.bin'),
        metadata_path=os.path.join(index_dir, 'faiss_metadata.pkl'),
        device=embedding_config['device']
    )
    
    print_progress(f"\n  正在生成 {len(chunks)} 个文本块的向量嵌入...")
    faiss_indexer.build_index(chunks)
    faiss_indexer.save_index()
    
    step2_time = time.time() - step2_start
    print_progress(f"\n⏱️  步骤2耗时: {step2_time:.1f}秒 ({step2_time/60:.1f}分钟)")
    print_progress(f"✅ FAISS索引已保存: {os.path.join(index_dir, 'faiss_index.bin')}")
    
    # ========== 步骤 3: 构建BM25索引 ==========
    print_progress("\n" + "=" * 60)
    print_progress("🔤 [3/3] 构建BM25关键词索引...")
    print_progress("=" * 60)
    
    step3_start = time.time()
    
    from src.indexer import BM25Indexer
    
    bm25_indexer = BM25Indexer(
        index_path=os.path.join(index_dir, 'bm25_index.pkl')
    )
    
    print_progress(f"  正在对 {len(chunks)} 个文本块进行分词和索引...")
    bm25_indexer.build_index(chunks)
    bm25_indexer.save_index()
    
    step3_time = time.time() - step3_start
    print_progress(f"\n⏱️  步骤3耗时: {step3_time:.1f}秒")
    print_progress(f"✅ BM25索引已保存: {os.path.join(index_dir, 'bm25_index.pkl')}")
    
    # ========== 完成 ==========
    total_time = time.time() - total_start
    
    print_progress("\n" + "=" * 60)
    print_progress("🎉 索引构建完成!")
    print_progress("=" * 60)
    print_progress(f"  📊 文本块数量: {len(chunks)}")
    print_progress(f"  📁 FAISS索引: {os.path.join(index_dir, 'faiss_index.bin')}")
    print_progress(f"  📁 BM25索引: {os.path.join(index_dir, 'bm25_index.pkl')}")
    print_progress(f"  ⏱️  总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
    print_progress("=" * 60 + "\n")


if __name__ == "__main__":
    main()
