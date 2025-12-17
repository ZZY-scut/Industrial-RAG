"""
索引模块 - FAISS向量索引 + BM25关键词索引
"""
import os
import json
import pickle
import logging
from typing import List, Dict, Any, Optional
import numpy as np

# 设置离线模式，避免尝试连接网络
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

logger = logging.getLogger(__name__)


class FAISSIndexer:
    """FAISS向量索引器"""
    
    def __init__(
        self,
        embedding_model_name: str = "/share/home/202520143336/.cache/modelscope/AI-ModelScope/bge-large-zh-v1.5",
        index_path: str = "indices/faiss_index.bin",
        metadata_path: str = "indices/faiss_metadata.pkl",
        device: str = "cuda"
    ):
        self.embedding_model_name = embedding_model_name
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.device = device
        
        self.index = None
        self.metadata = []
        self.embedding_model = None
        self.dimension = 1024
        
        self._init_embedding_model()
    
    def _init_embedding_model(self):
        """初始化Embedding模型（从本地路径加载）"""
        logger.info(f"加载Embedding模型: {self.embedding_model_name}")
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            
            # 检查GPU是否可用，如果不可用则回退到CPU
            if self.device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA不可用，回退到CPU模式")
                self.device = "cpu"
            
            # 直接从本地路径加载，不尝试下载
            self.embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
                local_files_only=True  # 强制使用本地文件
            )
            self.dimension = self.embedding_model.get_sentence_embedding_dimension()
            logger.info(f"Embedding模型加载成功，维度: {self.dimension}, 设备: {self.device}")
        except Exception as e:
            logger.error(f"Embedding模型加载失败: {e}")
            raise
    
    def build_index(self, chunks: List[Any]) -> None:
        """构建FAISS索引"""
        import faiss
        
        logger.info(f"构建FAISS索引，共 {len(chunks)} 个文本块")
        
        # 提取文本
        texts = [chunk.content for chunk in chunks]
        
        # 批量编码
        logger.info("生成向量嵌入...")
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        
        # 创建FAISS索引
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings.astype(np.float32))
        
        # 保存元数据
        self.metadata = [{
            'chunk_id': chunk.chunk_id,
            'filename': chunk.filename,
            'page_number': chunk.page_number,
            'content': chunk.content,
            'doc_title': chunk.doc_title,
            'char_count': chunk.char_count
        } for chunk in chunks]
        
        logger.info(f"FAISS索引构建完成，共 {self.index.ntotal} 个向量")
    
    def save_index(self) -> None:
        """保存索引到磁盘"""
        import faiss
        
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        logger.info(f"索引已保存: {self.index_path}")
    
    def load_index(self) -> bool:
        """从磁盘加载索引"""
        import faiss
        
        if not os.path.exists(self.index_path):
            logger.warning(f"索引文件不存在: {self.index_path}")
            return False
        
        try:
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            logger.info(f"索引加载成功，共 {self.index.ntotal} 个向量")
            return True
        except Exception as e:
            logger.error(f"索引加载失败: {e}")
            return False
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """语义搜索"""
        if self.index is None:
            logger.error("索引未加载")
            return []
        
        # 编码查询
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        ).astype(np.float32)
        
        # 搜索
        scores, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result['score'] = float(score)
                results.append(result)
        
        return results


class BM25Indexer:
    """BM25关键词索引器"""
    
    def __init__(self, index_path: str = "indices/bm25_index.pkl"):
        self.index_path = index_path
        self.bm25 = None
        self.metadata = []
        self.tokenized_corpus = []
    
    def _tokenize(self, text: str) -> List[str]:
        """中文分词"""
        import jieba
        return list(jieba.cut(text))
    
    def build_index(self, chunks: List[Any]) -> None:
        """构建BM25索引"""
        from rank_bm25 import BM25Okapi
        from tqdm import tqdm
        
        logger.info(f"构建BM25索引，共 {len(chunks)} 个文本块")
        print(f"\n🔤 开始分词处理 {len(chunks)} 个文本块...", flush=True)
        
        # 分词（带进度条）
        self.tokenized_corpus = []
        for chunk in tqdm(chunks, desc="分词处理", unit="块", ncols=100):
            self.tokenized_corpus.append(self._tokenize(chunk.content))
        
        print("📊 构建BM25索引...", flush=True)
        # 构建BM25
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        # 保存元数据
        self.metadata = [{
            'chunk_id': chunk.chunk_id,
            'filename': chunk.filename,
            'page_number': chunk.page_number,
            'content': chunk.content,
            'doc_title': chunk.doc_title,
            'char_count': chunk.char_count
        } for chunk in chunks]
        
        logger.info("BM25索引构建完成")
    
    def save_index(self) -> None:
        """保存索引"""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        with open(self.index_path, 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'metadata': self.metadata,
                'tokenized_corpus': self.tokenized_corpus
            }, f)
        
        logger.info(f"BM25索引已保存: {self.index_path}")
    
    def load_index(self) -> bool:
        """加载索引"""
        if not os.path.exists(self.index_path):
            logger.warning(f"BM25索引文件不存在: {self.index_path}")
            return False
        
        try:
            with open(self.index_path, 'rb') as f:
                data = pickle.load(f)
            self.bm25 = data['bm25']
            self.metadata = data['metadata']
            self.tokenized_corpus = data['tokenized_corpus']
            logger.info(f"BM25索引加载成功，共 {len(self.metadata)} 个文档")
            return True
        except Exception as e:
            logger.error(f"BM25索引加载失败: {e}")
            return False
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """关键词搜索"""
        if self.bm25 is None:
            logger.error("BM25索引未加载")
            return []
        
        # 分词查询
        tokenized_query = self._tokenize(query)
        
        # 计算分数
        scores = self.bm25.get_scores(tokenized_query)
        
        # 获取top_k结果
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                result = self.metadata[idx].copy()
                result['score'] = float(scores[idx])
                results.append(result)
        
        return results
