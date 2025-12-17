"""
搜索工具模块 - 支持关键词、语义和混合搜索
"""
import logging
from typing import List, Dict, Any, Literal, Optional
from dataclasses import dataclass, asdict

from .indexer import FAISSIndexer, BM25Indexer

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果"""
    chunk_id: str
    filename: str
    page_number: int
    content: str
    doc_title: str
    score: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SearchTool:
    """统一搜索工具，支持关键词、语义和混合搜索"""
    
    def __init__(
        self,
        faiss_indexer: FAISSIndexer,
        bm25_indexer: BM25Indexer,
        keyword_weight: float = 0.4,
        semantic_weight: float = 0.6
    ):
        self.faiss_indexer = faiss_indexer
        self.bm25_indexer = bm25_indexer
        self.keyword_weight = keyword_weight
        self.semantic_weight = semantic_weight
        
        logger.info(f"SearchTool初始化: keyword_weight={keyword_weight}, semantic_weight={semantic_weight}")
    
    def keyword_search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """关键词搜索（BM25）"""
        logger.info(f"关键词搜索: '{query[:50]}...'")
        
        raw_results = self.bm25_indexer.search(query, top_k)
        
        results = [SearchResult(
            chunk_id=r.get('chunk_id', ''),
            filename=r['filename'],
            page_number=r['page_number'],
            content=r['content'],
            doc_title=r['doc_title'],
            score=r['score']
        ) for r in raw_results]
        
        logger.info(f"关键词搜索返回 {len(results)} 个结果")
        return results
    
    def semantic_search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """语义搜索（FAISS）"""
        logger.info(f"语义搜索: '{query[:50]}...'")
        
        raw_results = self.faiss_indexer.search(query, top_k)
        
        results = [SearchResult(
            chunk_id=r.get('chunk_id', ''),
            filename=r['filename'],
            page_number=r['page_number'],
            content=r['content'],
            doc_title=r['doc_title'],
            score=r['score']
        ) for r in raw_results]
        
        logger.info(f"语义搜索返回 {len(results)} 个结果")
        return results
    
    def hybrid_search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """混合搜索（关键词 + 语义）"""
        logger.info(f"混合搜索: '{query[:50]}...'")
        
        # 获取更多候选结果
        search_top_k = top_k * 2
        
        keyword_results = self.keyword_search(query, search_top_k)
        semantic_results = self.semantic_search(query, search_top_k)
        
        # 归一化分数
        keyword_results = self._normalize_scores(keyword_results)
        semantic_results = self._normalize_scores(semantic_results)
        
        # 合并结果
        merged = {}
        
        for r in keyword_results:
            key = f"{r.filename}_{r.page_number}"
            merged[key] = {
                'result': r,
                'keyword_score': r.score,
                'semantic_score': 0.0
            }
        
        for r in semantic_results:
            key = f"{r.filename}_{r.page_number}"
            if key in merged:
                merged[key]['semantic_score'] = r.score
            else:
                merged[key] = {
                    'result': r,
                    'keyword_score': 0.0,
                    'semantic_score': r.score
                }
        
        # 计算融合分数
        fused_results = []
        for data in merged.values():
            fused_score = (
                self.keyword_weight * data['keyword_score'] +
                self.semantic_weight * data['semantic_score']
            )
            result = data['result']
            fused_results.append(SearchResult(
                chunk_id=result.chunk_id,
                filename=result.filename,
                page_number=result.page_number,
                content=result.content,
                doc_title=result.doc_title,
                score=fused_score
            ))
        
        # 排序并返回top_k
        fused_results.sort(key=lambda x: x.score, reverse=True)
        final_results = fused_results[:top_k]
        
        logger.info(f"混合搜索返回 {len(final_results)} 个结果")
        return final_results
    
    def search(
        self,
        query: str,
        search_type: Literal["keyword", "semantic", "hybrid"] = "hybrid",
        top_k: int = 5
    ) -> List[SearchResult]:
        """统一搜索接口"""
        if not query or not query.strip():
            return []
        
        query = query.strip()
        
        if search_type == "keyword":
            return self.keyword_search(query, top_k)
        elif search_type == "semantic":
            return self.semantic_search(query, top_k)
        else:
            return self.hybrid_search(query, top_k)
    
    def _normalize_scores(self, results: List[SearchResult]) -> List[SearchResult]:
        """归一化分数到[0,1]"""
        if not results:
            return results
        
        scores = [r.score for r in results]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            for r in results:
                r.score = 1.0
            return results
        
        for r in results:
            r.score = (r.score - min_score) / (max_score - min_score)
        
        return results
    
    def get_tool_schema(self) -> Dict[str, Any]:
        """获取工具调用Schema"""
        return {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "在工业文档数据库中搜索相关内容。支持三种搜索模式：keyword(关键词精确匹配)、semantic(语义相似度)、hybrid(混合搜索，推荐)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "搜索查询词"
                        },
                        "search_type": {
                            "type": "string",
                            "enum": ["keyword", "semantic", "hybrid"],
                            "description": "搜索类型：keyword(关键词)、semantic(语义)、hybrid(混合)",
                            "default": "hybrid"
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "返回结果数量",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            }
        }
