# Industrial-RAG Agent

基于 LangGraph 的工业文档智能问答系统，支持 Agent 自主决策的多轮检索。

## 特性

- **Agent 架构**: 基于 LangGraph 实现，Agent 自主决定搜索策略和迭代次数
- **混合检索**: 支持关键词搜索(BM25)、语义搜索(FAISS)和混合搜索
- **本地 LLM**: 使用 Qwen2.5-7B-Instruct 本地部署
- **中文优化**: BGE-large-zh-v1.5 嵌入模型，专为中文优化
- **OCR 支持**: PaddleOCR 处理扫描版 PDF 文档

## 系统架构

```
用户问题
    │
    ▼
┌─────────────────┐
│ analyze_question │  ← LLM分析问题，决定搜索策略
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ execute_search  │  ← 执行搜索（关键词/语义/混合）
└────────┬────────┘
         │
         ▼
┌─────────────────┐     继续搜索
│ evaluate_results│ ──────────┐
└────────┬────────┘           │
         │                    │
         │ 信息充足           │
         ▼                    │
┌─────────────────┐           │
│ generate_answer │           │
└────────┬────────┘           │
         │                    │
         ▼                    │
      最终答案 ◄──────────────┘
```

## 快速开始

### 1. 环境配置

```bash
# 运行环境配置脚本
bash setup_env.sh

# 或手动配置
conda create -n LC python=3.10 -y
conda activate LC
pip install -r requirements_new.txt
```

### 2. 构建索引

```bash
# 本地运行
conda activate LC
python build_index.py

# 或提交到集群
sbatch build_index.slurm
```

### 3. 运行系统

**命令行模式:**
```bash
conda activate LC
python main.py
```

**Web界面模式:**
```bash
conda activate LC
python web_app.py --port 7860

# 或提交到集群
sbatch run_web.slurm
```

访问 `http://localhost:7860` 打开Web界面。

## 项目结构

```
Industrial-RAG/
├── src/
│   ├── pdf_processor.py   # PDF处理与OCR
│   ├── indexer.py         # FAISS和BM25索引
│   ├── search_tool.py     # 搜索工具
│   ├── llm_model.py       # Qwen2.5模型封装
│   ├── state.py           # LangGraph状态定义
│   ├── agent_nodes.py     # Agent节点实现
│   └── graph.py           # LangGraph工作流
├── all_data/              # PDF文档目录
├── indices/               # 索引存储目录
├── config.yaml            # 配置文件
├── build_index.py         # 索引构建脚本
├── main.py                # 主程序
└── README.md
```

## 配置说明

编辑 `config.yaml` 自定义配置：

```yaml
# 模型配置
models:
  llm:
    name: "Qwen/Qwen2.5-7B-Instruct"
    temperature: 0.3
  embedding:
    name: "BAAI/bge-large-zh-v1.5"

# 检索配置
search:
  keyword_weight: 0.4    # 关键词权重
  semantic_weight: 0.6   # 语义权重

# Agent配置
agent:
  max_iterations: 5      # 最大搜索迭代次数
  min_results_threshold: 3  # 最小结果数阈值
```

## 搜索策略

Agent 会根据问题特点自动选择搜索策略：

| 策略 | 适用场景 | 示例 |
|------|----------|------|
| keyword | 包含具体型号、参数名称 | "GSK 980TDi 最大功率" |
| semantic | 概念性、描述性问题 | "如何进行故障诊断" |
| hybrid | 综合场景（默认） | "伺服电机报警处理方法" |

## 技术栈

- **框架**: LangGraph
- **LLM**: Qwen2.5-7B-Instruct
- **Embedding**: BGE-large-zh-v1.5
- **向量数据库**: FAISS
- **关键词检索**: BM25 (rank-bm25)
- **PDF处理**: PyMuPDF + PaddleOCR
