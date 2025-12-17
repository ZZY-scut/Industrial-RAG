"""
LangGraph状态定义
"""
from typing import TypedDict, List, Dict, Any, Optional, Annotated
from operator import add


class SearchIteration(TypedDict):
    """搜索迭代记录"""
    iteration: int
    query: str
    search_type: str
    num_results: int
    reasoning: str


class AgentState(TypedDict):
    """Agent状态"""
    # 用户输入
    question: str
    
    # 搜索相关
    search_iterations: Annotated[List[SearchIteration], add]
    all_results: List[Dict[str, Any]]
    current_query: str
    current_search_type: str
    used_strategies: List[str]  # 已使用的搜索策略列表
    
    # 控制流
    iteration_count: int
    should_continue: bool
    
    # 输出
    answer: str
    sources: List[Dict[str, Any]]
