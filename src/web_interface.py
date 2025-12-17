"""
Gradio Web界面模块 - 兼容 Gradio 6.0+
展示完整的Agent思考过程
"""
import logging
import json
from datetime import datetime
from typing import Dict, Any, List, Generator, Tuple
import gradio as gr

logger = logging.getLogger(__name__)


class ThinkingLog:
    """Agent思考过程记录器"""
    
    def __init__(self):
        self.logs = []
        self.start_time = None
    
    def start(self, question: str):
        """开始新的问答"""
        self.logs = []
        self.start_time = datetime.now()
        self.add("🚀 开始处理", f"问题: {question}")
    
    def add(self, stage: str, content: str, details: Dict = None):
        """添加日志"""
        elapsed = ""
        if self.start_time:
            elapsed = f"[{(datetime.now() - self.start_time).total_seconds():.1f}s]"
        
        log_entry = {
            "time": elapsed,
            "stage": stage,
            "content": content,
            "details": details or {}
        }
        self.logs.append(log_entry)
    
    def format(self) -> str:
        """格式化输出"""
        lines = []
        for log in self.logs:
            time_str = log["time"]
            lines.append(f"{time_str} {log['stage']}")
            lines.append(f"  {log['content']}")
            if log["details"]:
                for k, v in log["details"].items():
                    lines.append(f"    • {k}: {v}")
            lines.append("")
        return "\n".join(lines)


class WebInterface:
    """Gradio Web界面"""
    
    def __init__(self, agent):
        self.agent = agent
        self.thinking_log = ThinkingLog()
    
    def process_question(
        self,
        question: str,
        history: List[Dict[str, str]]
    ) -> Generator[Tuple[List[Dict[str, str]], str], None, None]:
        """
        处理用户问题（流式输出）
        
        Args:
            question: 用户问题
            history: 对话历史 (Gradio 6.0+ 使用 messages 格式)
            
        Yields:
            (更新后的历史, Agent思考过程)
        """
        if not question.strip():
            yield history, ""
            return
        
        # 初始化思考日志
        self.thinking_log.start(question)
        
        # 添加用户消息
        history = history + [{"role": "user", "content": question}]
        yield history, self.thinking_log.format()
        
        # 流式处理
        try:
            answer = ""
            sources = []
            total_results = 0
            iteration_count = 0
            
            for event in self.agent.query_with_stream(question):
                for node_name, state in event.items():
                    
                    if node_name == "analyze_question":
                        query = state.get("current_query", "")
                        search_type = state.get("current_search_type", "hybrid")
                        
                        self.thinking_log.add(
                            "📋 问题分析",
                            f"LLM分析问题并制定搜索策略",
                            {
                                "搜索类型": search_type,
                                "搜索词": query[:80] + ("..." if len(query) > 80 else ""),
                                "策略说明": self._get_strategy_desc(search_type)
                            }
                        )
                        yield history, self.thinking_log.format()
                        
                    elif node_name == "execute_search":
                        iterations = state.get("search_iterations", [])
                        all_results = state.get("all_results", [])
                        iteration_count = state.get("iteration_count", 0)
                        used_strategies = state.get("used_strategies", [])
                        
                        if iterations:
                            latest = iterations[-1]
                            # 计算策略覆盖情况
                            all_strategies = ["keyword", "semantic", "hybrid"]
                            coverage = f"{len(used_strategies)}/3 ({', '.join(used_strategies)})"
                            
                            self.thinking_log.add(
                                f"🔎 搜索执行 (第{latest['iteration']}轮)",
                                f"执行 {latest['search_type']} 搜索",
                                {
                                    "查询词": latest['query'][:60] + ("..." if len(latest['query']) > 60 else ""),
                                    "返回结果": f"{latest['num_results']} 条",
                                    "累计结果": f"{len(all_results)} 条",
                                    "策略覆盖": coverage
                                }
                            )
                        yield history, self.thinking_log.format()
                        
                    elif node_name == "evaluate_results":
                        should_continue = state.get("should_continue", False)
                        all_results = state.get("all_results", [])
                        iteration_count = state.get("iteration_count", 0)
                        used_strategies = state.get("used_strategies", [])
                        
                        # 计算未使用的策略
                        all_strategies = ["keyword", "semantic", "hybrid"]
                        unused = [s for s in all_strategies if s not in used_strategies]
                        
                        if should_continue:
                            new_query = state.get("current_query", "")
                            new_type = state.get("current_search_type", "hybrid")
                            self.thinking_log.add(
                                f"🤔 Agent自主决策 (第{iteration_count}轮)",
                                "Agent评估结果后决定继续搜索",
                                {
                                    "当前结果数": len(all_results),
                                    "Agent决策": "继续搜索 ➜",
                                    "新查询词": new_query[:60] + ("..." if len(new_query) > 60 else ""),
                                    "新搜索策略": f"{new_type} ({self._get_strategy_desc(new_type)})",
                                    "未用策略": ", ".join(unused) if unused else "全部已用",
                                    "剩余迭代": f"{5 - iteration_count} 次"
                                }
                            )
                        else:
                            if iteration_count >= 5:
                                reason = "达到最大迭代次数(5次)"
                            elif len(all_results) > 0:
                                reason = "Agent判断已找到足够信息"
                            else:
                                reason = "无法找到相关信息"
                            self.thinking_log.add(
                                f"✅ Agent决策完成 (第{iteration_count}轮)",
                                f"{reason}，准备生成答案",
                                {
                                    "最终结果数": len(all_results),
                                    "总搜索轮数": iteration_count,
                                    "已用策略": ", ".join(used_strategies),
                                    "Agent决策": "停止搜索 ✓"
                                }
                            )
                        yield history, self.thinking_log.format()
                        
                    elif node_name == "generate_answer":
                        answer = state.get("answer", "")
                        sources = state.get("sources", [])
                        total_results = len(state.get("all_results", []))
                        
                        self.thinking_log.add(
                            "💡 答案生成",
                            "基于搜索结果生成最终答案",
                            {
                                "参考文档数": len(sources),
                                "答案长度": f"{len(answer)} 字符"
                            }
                        )
                        yield history, self.thinking_log.format()
            
            # 格式化最终答案
            final_answer = answer
            if sources:
                final_answer += "\n\n---\n📚 **来源引用:**\n"
                for i, src in enumerate(sources[:5], 1):
                    final_answer += f"\n[{i}] {src['filename']} - 第{src['page_number']}页"
            
            # 添加助手回复
            history = history + [{"role": "assistant", "content": final_answer}]
            
            # 完成日志
            self.thinking_log.add(
                "🎉 处理完成",
                f"共进行 {iteration_count} 轮搜索，找到 {total_results} 条相关结果",
                {}
            )
            
            yield history, self.thinking_log.format()
            
        except Exception as e:
            logger.error(f"处理出错: {e}", exc_info=True)
            self.thinking_log.add("❌ 错误", str(e), {})
            history = history + [{"role": "assistant", "content": f"❌ 处理出错: {str(e)}"}]
            yield history, self.thinking_log.format()
    
    def _get_strategy_desc(self, search_type: str) -> str:
        """获取搜索策略描述"""
        descs = {
            "keyword": "关键词精确匹配，适合型号/参数查询",
            "semantic": "语义相似度搜索，适合概念性问题",
            "hybrid": "混合搜索，综合关键词和语义"
        }
        return descs.get(search_type, "未知策略")
    
    def clear_history(self) -> Tuple[List, str]:
        """清空对话历史"""
        self.thinking_log = ThinkingLog()
        return [], ""
    
    def create_interface(self) -> gr.Blocks:
        """创建Gradio界面"""
        
        with gr.Blocks(title="Industrial-RAG Agent") as interface:
            
            # 标题
            gr.HTML("""
                <div style="text-align: center; margin-bottom: 20px;">
                    <h1>🏭 Industrial-RAG Agent</h1>
                    <p style="color: #7f8c8d;">
                        基于 LangGraph 的工业文档智能问答系统 | 支持关键词、语义、混合检索 | Agent自主决策
                    </p>
                </div>
            """)
            
            with gr.Row():
                # 左侧：对话区域
                with gr.Column(scale=6):
                    chatbot = gr.Chatbot(
                        label="对话",
                        height=500
                    )
                    
                    with gr.Row():
                        question_input = gr.Textbox(
                            label="输入问题",
                            placeholder="请输入您的问题，例如：GSK 980TDi的最大功率是多少？",
                            lines=2,
                            scale=8
                        )
                        submit_btn = gr.Button(
                            "🚀 发送",
                            variant="primary",
                            scale=1
                        )
                    
                    with gr.Row():
                        clear_btn = gr.Button("🗑️ 清空对话", scale=1)
                        
                # 右侧：Agent思考过程面板
                with gr.Column(scale=4):
                    gr.HTML("<h3>🧠 Agent 思考过程</h3>")
                    thinking_display = gr.Textbox(
                        label="",
                        lines=25,
                        interactive=False
                    )
            
            # 示例问题
            gr.HTML("<h3>💡 示例问题</h3>")
            gr.Examples(
                examples=[
                    ["GSK 980TDi数控系统的主要技术参数有哪些？"],
                    ["伺服电机出现报警E-07如何处理？"],
                    ["如何进行机器人的日常维护保养？"],
                    ["数控系统的编程操作步骤是什么？"],
                    ["变频器参数设置方法"],
                ],
                inputs=question_input
            )
            
            # 系统信息
            with gr.Accordion("ℹ️ 系统信息", open=False):
                gr.Markdown("""
                **技术栈:**
                - 🤖 LLM: Qwen2.5-7B-Instruct (本地部署)
                - 🔤 Embedding: BGE-large-zh-v1.5
                - 📊 向量数据库: FAISS
                - 🔑 关键词检索: BM25
                - 📄 PDF处理: PyMuPDF + PaddleOCR
                - 🔄 工作流: LangGraph
                
                **Agent工作流程:**
                1. 📋 问题分析 - LLM分析问题，决定搜索策略
                2. 🔎 执行搜索 - 根据策略执行检索
                3. 🤔 结果评估 - LLM评估是否需要继续搜索
                4. ↻ 迭代搜索 - 如需要，调整策略继续搜索（最多5轮）
                5. 💡 生成答案 - 基于所有结果生成最终答案
                
                **搜索策略:**
                - `keyword`: 关键词精确匹配，适合包含具体型号、参数的问题
                - `semantic`: 语义相似度搜索，适合概念性问题
                - `hybrid`: 混合搜索，综合两种方法的优势
                """)
            
            # 事件绑定
            submit_btn.click(
                fn=self.process_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, thinking_display]
            ).then(
                fn=lambda: "",
                outputs=question_input
            )
            
            question_input.submit(
                fn=self.process_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, thinking_display]
            ).then(
                fn=lambda: "",
                outputs=question_input
            )
            
            clear_btn.click(
                fn=self.clear_history,
                outputs=[chatbot, thinking_display]
            )
        
        return interface
    
    def launch(
        self,
        server_name: str = "0.0.0.0",
        server_port: int = 7860,
        share: bool = False
    ):
        """启动Web服务"""
        interface = self.create_interface()
        
        logger.info(f"启动Web服务: http://{server_name}:{server_port}")
        
        interface.launch(
            server_name=server_name,
            server_port=server_port,
            share=share
        )


def create_web_interface(agent) -> WebInterface:
    """创建Web界面实例"""
    return WebInterface(agent)
