"""
LangGraph工作流定义 - Agent自主搜索架构
"""
import logging
from typing import Dict, Any

from langgraph.graph import StateGraph, START, END

from .state import AgentState
from .agent_nodes import AgentNodes
from .search_tool import SearchTool
from .llm_model import Qwen25Model

logger = logging.getLogger(__name__)


def create_agent_graph(
    llm: Qwen25Model,
    search_tool: SearchTool,
    max_iterations: int = 5,
    min_results_threshold: int = 3
) -> StateGraph:
    """
    创建Agent工作流图
    
    工作流程:
    1. analyze_question: 分析问题，决定搜索策略
    2. execute_search: 执行搜索
    3. evaluate_results: 评估结果，决定是否继续
    4. 如果继续 -> 回到 execute_search
    5. 如果停止 -> generate_answer: 生成最终答案
    """
    
    # 创建节点实例
    nodes = AgentNodes(
        llm=llm,
        search_tool=search_tool,
        max_iterations=max_iterations,
        min_results_threshold=min_results_threshold
    )
    
    # 创建状态图
    workflow = StateGraph(AgentState)
    
    # 添加节点
    workflow.add_node("analyze_question", nodes.analyze_question)
    workflow.add_node("execute_search", nodes.execute_search)
    workflow.add_node("evaluate_results", nodes.evaluate_results)
    workflow.add_node("generate_answer", nodes.generate_answer)
    
    # 添加边
    workflow.add_edge(START, "analyze_question")
    workflow.add_edge("analyze_question", "execute_search")
    workflow.add_edge("execute_search", "evaluate_results")
    
    # 条件边：根据评估结果决定下一步
    workflow.add_conditional_edges(
        "evaluate_results",
        nodes.should_continue_search,
        {
            "continue": "execute_search",  # 继续搜索
            "generate": "generate_answer"   # 生成答案
        }
    )
    
    workflow.add_edge("generate_answer", END)
    
    logger.info("Agent工作流图创建完成")
    
    return workflow.compile()


class IndustrialRAGAgent:
    """工业文档RAG Agent"""
    
    def __init__(
        self,
        llm: Qwen25Model,
        search_tool: SearchTool,
        max_iterations: int = 5,
        min_results_threshold: int = 3
    ):
        self.llm = llm
        self.search_tool = search_tool
        self.graph = create_agent_graph(
            llm=llm,
            search_tool=search_tool,
            max_iterations=max_iterations,
            min_results_threshold=min_results_threshold
        )
        
        logger.info("IndustrialRAGAgent初始化完成")
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        处理用户问题
        
        Args:
            question: 用户问题
            
        Returns:
            包含answer、sources、search_iterations的字典
        """
        logger.info(f"处理问题: {question[:50]}...")
        
        # 初始状态
        initial_state = AgentState(
            question=question,
            search_iterations=[],
            all_results=[],
            current_query="",
            current_search_type="hybrid",
            used_strategies=[],  # 已使用的搜索策略
            iteration_count=0,
            should_continue=True,
            answer="",
            sources=[]
        )
        
        # 执行工作流
        final_state = self.graph.invoke(initial_state)
        
        # 返回结果
        return {
            "answer": final_state["answer"],
            "sources": final_state["sources"],
            "search_iterations": final_state.get("search_iterations", []),
            "total_results": len(final_state.get("all_results", []))
        }
    
    def query_with_stream(self, question: str):
        """
        流式处理用户问题（用于实时显示进度）
        
        Yields:
            中间状态和最终结果
        """
        logger.info(f"流式处理问题: {question[:50]}...")
        
        initial_state = AgentState(
            question=question,
            search_iterations=[],
            all_results=[],
            current_query="",
            current_search_type="hybrid",
            used_strategies=[],  # 已使用的搜索策略
            iteration_count=0,
            should_continue=True,
            answer="",
            sources=[]
        )
        
        # 流式执行
        for event in self.graph.stream(initial_state):
            yield event
