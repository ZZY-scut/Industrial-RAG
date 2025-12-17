#!/bin/bash
# Industrial-RAG 环境配置脚本

set -e

# 设置代理（如果需要）
export http_proxy=http://login04:3128
export https_proxy=http://login04:3128

# 或者清除代理
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY

echo "=========================================="
echo "Industrial-RAG 环境配置"
echo "=========================================="

# 检查conda
if ! command -v conda &> /dev/null; then
    echo "❌ 未找到conda，请先安装Anaconda或Miniconda"
    exit 1
fi

# 初始化conda
source ~/anaconda3/etc/profile.d/conda.sh

# 检查LC环境是否存在
if conda env list | grep -q "^LC "; then
    echo "✅ LC环境已存在"
else
    echo "📦 创建LC conda环境..."
    # 使用清华镜像源加速
    conda create -n LC python=3.10 -y \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
fi

# 激活环境
echo "🔄 激活LC环境..."
conda activate LC

# 配置pip使用清华镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 安装PyTorch (CUDA 11.8)
echo "📦 安装PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装核心依赖
echo "📦 安装核心依赖..."
pip install langgraph langchain langchain-community langchain-huggingface

# 安装LLM相关
echo "📦 安装LLM相关..."
pip install transformers accelerate modelscope

# 安装向量检索
echo "📦 安装向量检索..."
pip install faiss-cpu sentence-transformers

# 安装关键词检索
echo "📦 安装关键词检索..."
pip install jieba rank-bm25

# 安装PDF处理
echo "📦 安装PDF处理..."
pip install pymupdf

# 安装PaddleOCR
echo "📦 安装PaddleOCR..."
pip install paddlepaddle-gpu paddleocr

# 安装Web界面
echo "📦 安装Gradio..."
pip install gradio

# 安装工具库
echo "📦 安装工具库..."
pip install python-dotenv tqdm pyyaml numpy

echo ""
echo "=========================================="
echo "✅ 环境配置完成!"
echo "=========================================="
echo ""
echo "使用方法:"
echo "  1. 激活环境: conda activate LC"
echo "  2. 构建索引: python build_index.py"
echo "  3. 运行系统: python main.py"
echo ""
