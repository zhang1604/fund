#!/bin/bash

# 安装 Anaconda
echo "开始安装 Anaconda..."
# 下载 Anaconda 安装脚本（使用 --no-check-certificate 避免证书问题）
wget --no-check-certificate https://repo.anaconda.com/archive/Anaconda3-2024.06-1-Linux-x86_64.sh -O ~/anaconda_installer.sh
# 运行安装脚本
bash ~/anaconda_installer.sh -b -p $HOME/anaconda3
# 将 Anaconda 添加到 PATH（立即生效）
export PATH="$HOME/anaconda3/bin:$PATH"
echo 'export PATH="$HOME/anaconda3/bin:$PATH"' >> ~/.bashrc
# 验证 Anaconda 安装
$HOME/anaconda3/bin/conda --version

# 安装 PM2
echo "开始安装 PM2..."
# 检查是否已安装 Node.js
if ! command -v node &> /dev/null; then
    # 安装 Node.js（PM2 依赖 Node.js）
    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y nodejs npm
    elif command -v yum &> /dev/null; then
        sudo yum install -y nodejs npm
    elif command -v dnf &> /dev/null; then
        sudo dnf install -y nodejs npm
    else
        echo "无法安装 Node.js: 未找到包管理器 (apt-get/yum/dnf)"
    fi
else
    echo "Node.js 已安装"
fi

# 检查 npm 是否可用
if command -v npm &> /dev/null; then
    sudo npm install -g pm2
    pm2 --version
else
    echo "警告: npm 未安装，PM2 将无法安装"
fi

# 创建 Python 3.11 的 Alpha 环境
echo "创建 Python 3.11 的 Alpha 环境..."
# 设置 Anaconda 路径
CONDA_PATH=$HOME/anaconda3/bin
# 激活 conda
source $HOME/anaconda3/etc/profile.d/conda.sh
# 创建新的环境
$CONDA_PATH/conda create -n Alpha python=3.11 -y
# 激活环境
conda activate Alpha
# 验证 Python 版本
python --version

# 安装 xbx-py11 库
echo "安装 xbx-py11 库..."
pip install xbx-py11

# 安装项目依赖
echo "安装项目依赖..."
pip install -r $HOME/基金轮动/requirements.txt


# 完成
echo "Anaconda、PM2、和Python环境安装完成，且安装了xbx-py11库。"

# 启动新的交互式 shell，保持在虚拟环境中
exec $SHELL
exit
