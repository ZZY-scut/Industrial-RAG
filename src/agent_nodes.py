"""
Agent节点模块 - LangGraph节点实现
"""
import logging
from typing import Dict, Any, List, Literal

from .state import AgentState, SearchIteration
from .search_tool import SearchTool, SearchResult
from .llm_model import Qwen25Model

logger = logging.getLogger(__name__)


class AgentNodes:
    """Agent节点集合"""
    
    def __init__(
        self,
        llm: Qwen25Model,
        search_tool: SearchTool,
        max_iterations: int = 5,
        min_results_threshold: int = 3
    ):
        self.llm = llm
        self.search_tool = search_tool
        self.max_iterations = max_iterations
        self.min_results_threshold = min_results_threshold
    
    def analyze_question(self, state: AgentState) -> AgentState:
        """分析问题，生成初始搜索策略"""
        question = state["question"]
        logger.info(f"分析问题: {question[:50]}...")
        
        # 使用LLM分析问题并决定搜索策略
        messages = [
            {"role": "system", "content": """你是一个工业文档搜索专家。分析用户问题，决定最佳搜索策略。

请输出JSON格式：
{
    "query": "搜索查询词",
    "search_type": "keyword/semantic/hybrid",
    "reasoning": "选择该策略的原因"
}

策略选择指南：
- keyword: 问题包含具体型号、参数名称、专业术语时使用
- semantic: 问题是概念性、描述性的，需要理解语义时使用  
- hybrid: 不确定时使用，综合两种方法的优势"""},
            {"role": "user", "content": f"问题：{question}"}
        ]
        
        response = self.llm.generate(messages, temperature=0.1, max_tokens=200)
        
        # 解析响应
        import json
        import re
        
        try:
            # 尝试提取JSON
            json_match = re.search(r'\{[^{}]+\}', response.content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                query = result.get("query", question)
                search_type = result.get("search_type", "hybrid")
                reasoning = result.get("reasoning", "默认策略")
            else:
                query = question
                search_type = "hybrid"
                reasoning = "无法解析LLM响应，使用默认策略"
        except:
            query = question
            search_type = "hybrid"
            reasoning = "解析失败，使用默认策略"
        
        logger.info(f"搜索策略: type={search_type}, query={query[:30]}...")
        
        return {
            **state,
            "current_query": query,
            "current_search_type": search_type,
            "iteration_count": 0,
            "all_results": [],
            "search_iterations": [],
            "used_strategies": [],  # 初始化已使用策略列表
            "should_continue": True
        }
    
    def execute_search(self, state: AgentState) -> AgentState:
        """执行搜索"""
        query = state["current_query"]
        search_type = state["current_search_type"]
        iteration = state["iteration_count"] + 1
        
        logger.info(f"执行搜索 (迭代 {iteration}): type={search_type}, query={query[:30]}...")
        
        # 执行搜索
        results = self.search_tool.search(
            query=query,
            search_type=search_type,
            top_k=5
        )
        
        # 记录搜索迭代
        search_iteration = SearchIteration(
            iteration=iteration,
            query=query,
            search_type=search_type,
            num_results=len(results),
            reasoning=f"第{iteration}次搜索"
        )
        
        # 合并结果（去重）
        existing_ids = {r.get('chunk_id') for r in state.get("all_results", [])}
        new_results = [r.to_dict() for r in results if r.chunk_id not in existing_ids]
        all_results = state.get("all_results", []) + new_results
        
        logger.info(f"搜索返回 {len(results)} 个结果，新增 {len(new_results)} 个")
        
        # 更新已使用的策略列表
        used_strategies = state.get("used_strategies", []).copy()
        if search_type not in used_strategies:
            used_strategies.append(search_type)
        
        return {
            **state,
            "iteration_count": iteration,
            "all_results": all_results,
            "search_iterations": [search_iteration],
            "used_strategies": used_strategies
        }
    
    def evaluate_results(self, state: AgentState) -> AgentState:
        """
        评估搜索结果，决定是否继续搜索
        
        核心逻辑：
        1. 前3次迭代强制遍历所有策略(keyword/semantic/hybrid)
        2. 之后由Agent(LLM)自主决策搜索策略
        3. 只有达到最大迭代次数才强制停止
        4. 如果LLM判断未找到用户需要的答案，必须继续迭代
        """
        iteration = state["iteration_count"]
        all_results = state["all_results"]
        question = state["question"]
        current_query = state.get("current_query", question)
        current_search_type = state.get("current_search_type", "hybrid")
        used_strategies = state.get("used_strategies", [])
        
        # 所有可用的搜索策略
        all_strategies = ["keyword", "semantic", "hybrid"]
        unused_strategies = [s for s in all_strategies if s not in used_strategies]
        
        logger.info(f"评估结果: 迭代={iteration}/{self.max_iterations}, 结果数={len(all_results)}, 已用策略={used_strategies}, 未用策略={unused_strategies}")
        
        # 唯一的硬性终止条件：达到最大迭代次数
        if iteration >= self.max_iterations:
            logger.info(f"达到最大迭代次数({self.max_iterations})，停止搜索")
            return {**state, "should_continue": False}
        
        # 【核心逻辑】如果还有未使用的策略，强制使用（确保3种策略都至少执行一遍）
        if unused_strategies:
            next_strategy = unused_strategies[0]
            logger.info(f"强制使用未尝试的策略: {next_strategy} (确保策略全覆盖)")
            return {
                **state,
                "should_continue": True,
                "current_query": question,  # 使用原问题
                "current_search_type": next_strategy
            }
        
        # 构建结果摘要供LLM评估
        if len(all_results) > 0:
            results_summary = "\n".join([
                f"- {r['filename']} 第{r['page_number']}页: {r['content'][:150]}..."
                for r in all_results[:5]
            ])
        else:
            results_summary = "（无搜索结果）"
        
        # 完全由LLM自主决策：是否继续、使用什么策略、使用什么查询词
        messages = [
            {"role": "system", "content": f"""你是工业文档搜索Agent。你需要评估当前搜索结果，并自主决定下一步行动。

当前状态：
- 这是第 {iteration} 次搜索，最多可以搜索 {self.max_iterations} 次
- 还剩 {self.max_iterations - iteration} 次搜索机会
- 已使用的搜索策略: {used_strategies}
- 尚未使用的策略: {unused_strategies if unused_strategies else "全部策略已使用"}

你的任务：
1. 判断当前结果是否能够回答用户的问题
2. 如果不能回答或信息不足，必须继续搜索
3. 自主选择最佳的搜索策略和查询词

搜索策略说明：
- keyword: 关键词精确匹配(BM25)，适合包含具体型号、参数名称、专业术语的问题
- semantic: 语义相似度搜索(向量检索)，适合概念性、描述性问题
- hybrid: 混合搜索，综合两种方法，适合不确定时使用

决策规则：
- 如果结果与问题高度相关且信息充足，可以停止搜索
- 如果结果不相关、信息不足、或没有找到答案，必须继续搜索
- 继续搜索时，优先尝试尚未使用的策略
- 尝试不同的查询词表述方式

输出JSON格式：
如果需要继续搜索：
{{"continue": true, "query": "新的搜索查询词", "search_type": "keyword/semantic/hybrid", "reason": "继续搜索的原因"}}

如果信息已充足可以回答问题：
{{"continue": false, "reason": "停止搜索的原因，说明为什么当前结果足以回答问题"}}

重要：如果当前结果无法回答用户问题，必须输出 continue: true！"""},
            {"role": "user", "content": f"""用户问题：{question}

当前搜索词：{current_query}
当前搜索类型：{current_search_type}
当前结果数量：{len(all_results)} 条

搜索结果摘要：
{results_summary}

请评估并决定下一步行动："""}
        ]
        
        response = self.llm.generate(messages, temperature=0.2, max_tokens=300)
        
        import json
        import re
        
        try:
            json_match = re.search(r'\{[^{}]+\}', response.content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                should_continue = result.get("continue", True)  # 默认继续
                reason = result.get("reason", "")
                
                if should_continue:
                    new_query = result.get("query", question)
                    new_search_type = result.get("search_type", "hybrid")
                    # 验证搜索类型
                    if new_search_type not in all_strategies:
                        new_search_type = "hybrid"
                    logger.info(f"Agent决定继续搜索: query={new_query[:40]}..., type={new_search_type}, reason={reason[:50]}...")
                    return {
                        **state,
                        "should_continue": True,
                        "current_query": new_query,
                        "current_search_type": new_search_type
                    }
                else:
                    # LLM认为结果充足（此时所有策略都已使用过）
                    logger.info(f"Agent判断信息充足: {reason[:80]}...")
                    return {**state, "should_continue": False}
        except Exception as e:
            logger.warning(f"解析LLM响应失败: {e}")
        
        # 解析失败时，默认继续搜索（此时所有策略都已使用过）
        logger.info(f"LLM响应解析失败，默认继续搜索")
        # 所有策略都用过了，轮换策略
        fallback_types = {"hybrid": "keyword", "keyword": "semantic", "semantic": "hybrid"}
        new_search_type = fallback_types.get(current_search_type, "hybrid")
        
        return {
            **state,
            "should_continue": True,
            "current_query": question,  # 回到原问题
            "current_search_type": new_search_type
        }
    
    def generate_answer(self, state: AgentState) -> AgentState:
        """生成最终答案"""
        question = state["question"]
        all_results = state["all_results"]
        search_iterations = state.get("search_iterations", [])
        
        logger.info(f"生成答案: 基于 {len(all_results)} 个搜索结果")
        
        if not all_results:
            return {
                **state,
                "answer": "抱歉，未找到相关信息来回答您的问题。",
                "sources": []
            }
        
        # 构建上下文
        context_parts = []
        for i, r in enumerate(all_results[:5], 1):
            context_parts.append(
                f"[{i}] 文件: {r['filename']}, 页码: {r['page_number']}\n"
                f"内容: {r['content']}"
            )
        context = "\n\n".join(context_parts)
        
        # 生成答案
        messages = [
            {"role": "system", "content": """你是一个专业的工业文档问答助手。根据提供的搜索结果回答用户问题。

要求：
1. 基于搜索结果准确回答，不要编造
2. 在答案中标注信息来源 [文件名-页码]
3. 保持技术术语的原始表达
4. 如果信息不足，诚实说明"""},
            {"role": "user", "content": f"问题：{question}\n\n搜索结果：\n{context}"}
        ]
        
        response = self.llm.generate(messages, temperature=0.3, max_tokens=1024)
        
        # 提取来源
        sources = []
        seen = set()
        for r in all_results:
            key = f"{r['filename']}_{r['page_number']}"
            if key not in seen:
                sources.append({
                    "filename": r['filename'],
                    "page_number": r['page_number'],
                    "excerpt": r['content'][:200]
                })
                seen.add(key)
        
        return {
            **state,
            "answer": response.content,
            "sources": sources
        }
    
    def should_continue_search(self, state: AgentState) -> Literal["continue", "generate"]:
        """条件边：决定是否继续搜索"""
        if state.get("should_continue", False):
            return "continue"
        return "generate"
