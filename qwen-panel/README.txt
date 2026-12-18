Ubuntu CUDA 机器，Python 3.10+，Ollama，nvidia-smi。无需 pip。
在本目录执行 bash run-panel.sh。使用本机默认端口 11434，勿把 OLLAMA_HOST 指到别的服务器。
脚本按需拉取两个指定模型。请确保有 15 GB 以上空闲磁盘，建议显存 12 GB 或以上。
运行中断可在相同环境下重复执行，保留 outputs。成功后只返回 qwen-results.zip。
若机器没有 Ollama，请先按 https://ollama.com/download/linux 安装。
离线校验题目可用 python3 panel.py --check。
提示词均在 panel.jsonl 的 prompt 字段，不需要人工输入。仅发送 prompt 给本机模型。
来源为既有项目 cases-holdout.jsonl，SHA256 为 851c83eb203f8507a29012d0f8e0700740e354bf5e8e8767e0b5ce80415552fd。
固定题目顺序，60 条上界规则，仅取等值，摘录和改写各两种表达、两种答案映射。每模型 480 条。
温度 0，seed 42，输出上限 8，窗口 2048，think=false。禁止修改、筛选或人工补录回答。
