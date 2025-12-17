#!/bin/bash
#SBATCH --job-name=test          # 作业名
#SBATCH --partition=gpuA800                # GPU队列
#SBATCH -N 1                               # 1个节点
#SBATCH --ntasks-per-node=1                # 每节点1个任务
#SBATCH --cpus-per-task=8                  # 1:8的GPU:CPU配比
#SBATCH --gres=gpu:1                       # n块GPU
#SBATCH --time=14400                       # 10天
#SBATCH --mail-type=begin                  # 作业开始时发邮件
#SBATCH --mail-type=end                    # 作业结束时发邮件
#SBATCH --mail-user=790335643@qq.com
#SBATCH --output=/share/home/202520143336/outputlog/%j.out                 # 输出文件
#SBATCH --error=/share/home/202520143336/outputlog/%j.err                 # 输出文件

echo "=========================================="
echo "Industrial-RAG Web App 启动"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "=========================================="

# 创建日志目录
mkdir -p logs

# 初始化conda
source ~/anaconda3/etc/profile.d/conda.sh

# 激活环境
conda activate LC

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/share/home/202520143336/.cache/huggingface
export MODELSCOPE_CACHE=/share/home/202520143336/.cache/modelscope

# 切换到项目目录
cd /share/home/202520143336/project/Industrial-RAG

# 显示GPU信息
echo ""
echo "GPU信息:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# 获取节点IP
NODE_IP=$(hostname -i)
PORT=7860

echo ""
echo "=========================================="
echo "🌐 Web服务将在以下地址启动:"
echo "   http://${NODE_IP}:${PORT}"
echo "=========================================="
echo ""

# 启动Web应用
python web_app.py --host 0.0.0.0 --port ${PORT}
