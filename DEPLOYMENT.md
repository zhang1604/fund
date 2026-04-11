# 基金轮动系统 - Ubuntu服务器部署指南

## 快速开始（一键安装）

```bash
# 1. 上传项目文件到服务器

# 2. 添加执行权限
chmod +x install.sh

# 3. 运行安装脚本（自动安装所有依赖并配置定时任务）
sudo ./install.sh

# 4. 修改企业微信webhook地址
vim config.py

# 5. 测试运行
./run_server.sh
```

安装脚本参数：
```bash
# 跳过系统依赖安装
sudo ./install.sh --skip-system-deps

# 跳过定时任务配置
sudo ./install.sh --skip-cron

# 自定义执行时间（默认08:00）
sudo ./install.sh --schedule-time 09:30
```

---

## 目录结构

```
基金轮动/
├── install.sh              # 一键安装脚本
├── server_main.py          # 服务器主程序
├── run_server.sh           # 启动脚本
├── requirements.txt        # Python依赖清单
├── fund-rotation.service   # Systemd服务文件
├── fund-rotation.timer     # Systemd定时器文件
├── config.py               # 主配置文件
├── strategy/               # 策略配置目录
│   ├── config_ADX_RSI_ATR.py
│   ├── config_Vr_CciBiasRatioStd_Ema7Slope.py
│   └── ER_BearishCompositeSingle_MAAMT.py
├── program/                # 核心程序模块
│   ├── step1_prepare_data.py
│   ├── step2_calculate_factors.py
│   ├── step3_select_fund.py
│   ├── step4_simulate_performance.py
│   └── utils/
│       ├── wechat_notifier.py
│       └── get_fund_in_data_ths.py
└── data/                   # 数据目录
    ├── logs/               # 日志文件
    ├── 回测结果/
    └── fund-in-candle-csv/ # 基金数据
```

## 一、环境准备

### 1.1 系统要求

- Ubuntu 20.04 LTS 或更高版本
- Python 3.8 或更高版本
- 至少 4GB 内存
- 至少 20GB 可用磁盘空间

### 1.2 安装系统依赖

```bash
# 更新系统包
sudo apt update && sudo apt upgrade -y

# 安装Python和pip
sudo apt install -y python3 python3-pip python3-venv

# 安装其他依赖
sudo apt install -y build-essential libssl-dev libffi-dev
```

### 1.3 创建项目目录

```bash
# 创建项目目录
mkdir -p /home/user/基金轮动
cd /home/user/基金轮动

# 上传项目文件到该目录
```

## 二、Python环境配置

### 2.1 创建虚拟环境

```bash
cd /home/user/基金轮动

# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate
```

### 2.2 安装Python依赖

创建 `requirements.txt` 文件：

```txt
pandas>=1.5.0
numpy>=1.21.0
akshare>=1.10.0
mootdx>=0.5.0
requests>=2.28.0
openpyxl>=3.0.0
tqdm>=4.64.0
schedule>=1.1.0
ta-lib>=0.4.25
```

安装依赖：

```bash
# 安装TA-Lib（需要先安装系统依赖）
sudo apt install -y libta-lib0-dev

# 安装Python依赖
pip install -r requirements.txt

# 如果TA-Lib安装失败，可以使用以下命令
pip install TA-Lib --pre
```

## 三、定时任务配置

提供两种定时任务配置方式：**Crontab**（推荐）和 **Systemd Timer**。

### 3.1 使用Crontab配置定时任务（推荐）

```bash
# 编辑crontab
crontab -e

# 添加以下内容（每天早上8:00执行）
0 8 * * * /home/user/基金轮动/run_server.sh >> /home/user/基金轮动/data/logs/cron.log 2>&1

# 仅在工作日执行（周一到周五早上8:00）
0 8 * * 1-5 /home/user/基金轮动/run_server.sh >> /home/user/基金轮动/data/logs/cron.log 2>&1
```

### 3.2 Crontab时间说明

```
┌───────────── 分钟 (0 - 59)
│ ┌───────────── 小时 (0 - 23)
│ │ ┌───────────── 日 (1 - 31)
│ │ │ ┌───────────── 月 (1 - 12)
│ │ │ │ ┌───────────── 星期几 (0 - 6，0表示周日)
│ │ │ │ │
* * * * * command
```

常用示例：
- `0 8 * * *` - 每天早上8:00
- `0 8 * * 1-5` - 周一到周五早上8:00
- `30 9 * * 1-5` - 周一到周五早上9:30
- `0 */2 * * *` - 每2小时执行一次

### 3.3 使用Systemd Timer配置定时任务（备选）

```bash
# 复制服务文件到systemd目录
sudo cp fund-rotation.service /etc/systemd/system/
sudo cp fund-rotation.timer /etc/systemd/system/

# 修改服务文件中的路径（根据实际情况）
sudo sed -i 's|/home/user/基金轮动|/your/actual/path|g' /etc/systemd/system/fund-rotation.service

# 重新加载systemd配置
sudo systemctl daemon-reload

# 启用并启动定时器
sudo systemctl enable fund-rotation.timer
sudo systemctl start fund-rotation.timer

# 查看定时器状态
sudo systemctl status fund-rotation.timer
sudo systemctl list-timers
```

### 3.4 设置脚本权限

```bash
# 给启动脚本添加执行权限
chmod +x /home/user/基金轮动/run_server.sh

# 确保Python脚本有执行权限
chmod +x /home/user/基金轮动/server_main.py
```

## 四、配置文件修改

### 4.1 修改主配置文件

编辑 `config.py`，修改以下配置：

```python
# 数据配置 - 修改为Linux路径
data_config = {
    'fund_path': '/home/user/基金轮动/data/fund-in-candle-csv',
    'start_date': '2020-01-01',
    'fund_type': ['股票型'],
    'black_list': [],
    'min_kline_num': 250 * 5,
}

# 输出配置
output_config = {
    'output_path': '/home/user/基金轮动/data/回测结果',
}

# 通知配置 - 修改为企业微信webhook地址
notification_config = {
    'webhook_url': 'https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR_KEY',
}
```

### 4.2 修改策略配置文件

同样需要修改 `strategy/` 目录下的配置文件中的路径配置。

## 五、日志管理

### 5.1 日志文件位置

- 主日志: `/home/user/基金轮动/data/logs/fund_rotation_YYYYMM.log`
- Cron日志: `/home/user/基金轮动/data/logs/cron.log`

### 5.2 日志轮转配置

创建 `/etc/logrotate.d/fund-rotation` 文件：

```
/home/user/基金轮动/data/logs/*.log {
    daily
    rotate 30
    compress
    delaycompress
    missingok
    notifempty
    create 644 user user
}
```

### 5.3 查看日志

```bash
# 查看最新日志
tail -f /home/user/基金轮动/data/logs/fund_rotation_*.log

# 查看Cron日志
tail -f /home/user/基金轮动/data/logs/cron.log

# 搜索特定日期的日志
grep "2024-01-01" /home/user/基金轮动/data/logs/fund_rotation_*.log
```

## 六、监控与维护

### 6.1 检查定时任务状态

```bash
# 查看当前用户的crontab
crontab -l

# 查看cron服务状态
sudo systemctl status cron

# 查看cron执行日志
grep CRON /var/log/syslog
```

### 6.2 手动运行测试

```bash
# 激活虚拟环境
cd /home/user/基金轮动
source venv/bin/activate

# 手动运行主程序
python3 server_main.py

# 或使用启动脚本
./run_server.sh
```

### 6.3 磁盘空间监控

```bash
# 查看磁盘使用情况
df -h

# 查看项目目录大小
du -sh /home/user/基金轮动

# 清理旧日志（保留最近30天）
find /home/user/基金轮动/data/logs -name "*.log" -mtime +30 -delete
```

## 七、故障排查

### 7.1 常见问题

**问题1: 权限不足**
```bash
# 解决方案：修改文件所有者
sudo chown -R user:user /home/user/基金轮动
```

**问题2: Python模块找不到**
```bash
# 检查虚拟环境是否激活
which python3

# 重新安装依赖
source venv/bin/activate
pip install -r requirements.txt
```

**问题3: 数据获取失败**
```bash
# 检查网络连接
ping baidu.com

# 检查mootdx配置
python3 -c "from mootdx.quotes import Quotes; print(Quotes.factory(market='std', bestip=True))"
```

**问题4: 企业微信通知失败**
```bash
# 测试webhook
curl -X POST "YOUR_WEBHOOK_URL" \
  -H "Content-Type: application/json" \
  -d '{"msgtype":"text","text":{"content":"测试消息"}}'
```

### 7.2 错误日志分析

```bash
# 查看最近的错误
grep -i "error\|exception\|failed" /home/user/基金轮动/data/logs/fund_rotation_*.log | tail -50

# 查看特定配置的错误
grep "config_ADX_RSI_ATR" /home/user/基金轮动/data/logs/fund_rotation_*.log
```

## 八、安全建议

### 8.1 配置文件安全

```bash
# 限制配置文件访问权限
chmod 600 /home/user/基金轮动/config.py
chmod 600 /home/user/基金轮动/strategy/*.py
```

### 8.2 防火墙配置

```bash
# 如果需要限制出站连接，可以配置防火墙
sudo ufw allow out 80/tcp
sudo ufw allow out 443/tcp
sudo ufw enable
```

## 九、备份策略

### 9.1 数据备份脚本

创建 `/home/user/基金轮动/backup.sh`：

```bash
#!/bin/bash
BACKUP_DIR="/home/user/backup"
PROJECT_DIR="/home/user/基金轮动"
DATE=$(date +%Y%m%d)

mkdir -p "$BACKUP_DIR"

# 备份数据和配置
tar -czf "$BACKUP_DIR/fund_rotation_$DATE.tar.gz" \
    -C "$PROJECT_DIR" \
    data/ \
    config.py \
    strategy/

# 删除30天前的备份
find "$BACKUP_DIR" -name "fund_rotation_*.tar.gz" -mtime +30 -delete

echo "备份完成: $BACKUP_DIR/fund_rotation_$DATE.tar.gz"
```

### 9.2 配置备份定时任务

```bash
# 每天凌晨2点执行备份
0 2 * * * /home/user/基金轮动/backup.sh >> /home/user/基金轮动/data/logs/backup.log 2>&1
```

## 十、升级与更新

### 10.1 更新代码

```bash
cd /home/user/基金轮动

# 备份当前版本
cp -r . ../基金轮动_backup_$(date +%Y%m%d)

# 上传新代码后重启
```

### 10.2 更新依赖

```bash
source venv/bin/activate
pip install --upgrade -r requirements.txt
```

---

## 快速部署清单

- [ ] 1. 安装系统依赖
- [ ] 2. 创建虚拟环境
- [ ] 3. 安装Python依赖
- [ ] 4. 上传项目文件
- [ ] 5. 修改配置文件路径
- [ ] 6. 配置企业微信webhook
- [ ] 7. 设置脚本执行权限
- [ ] 8. 配置crontab定时任务
- [ ] 9. 手动测试运行
- [ ] 10. 检查日志输出

如有问题，请查看日志文件或联系系统管理员。
