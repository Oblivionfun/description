# Quick Start Guide - Qwen Caption Generation

## ⚡ 80GB 显存用户请看这里！

**你有 80GB 显存，强烈推荐使用批处理优化版本！**

- 原版预计时间: 10-15 小时
- **批处理版预计时间: 1.5-2.5 小时** ⚡

**使用批处理版本**:
```bash
python3 qwen_generate_full_batch.py  # 批处理版本（推荐！）
```

详细说明见 `BATCH_OPTIMIZATION.md`

---

## 快速开始（3 步）

### Step 1: 检查环境

```bash
cd /root/xingyu/Description/03_caption_generation
python3 check_environment.py
```

确保所有关键检查都通过（显示 ✓）。

### Step 2: 测试运行（推荐）

编辑 `qwen_generate_full.py`，设置测试模式：

```python
# 第 18 行附近
GENERATE_SPLIT = "mini_train"  # 只测试 mini_train
LIMIT_FRAMES_PER_SCENE = 5     # 每个场景只处理 5 帧
```

运行测试：
```bash
python3 qwen_generate_full.py
```

测试应该在几分钟内完成，检查输出文件：
```bash
ls -lh ../02_caption_template/generated_captions/
```

### Step 3: 完整生成

确认测试结果正确后，修改配置为完整模式：

```python
# 第 18 行附近
GENERATE_SPLIT = "both"        # 生成 mini_train 和 mini_val
LIMIT_FRAMES_PER_SCENE = None  # 处理所有帧
```

运行完整生成（建议使用 screen 或 tmux）：
```bash
# 使用 screen
screen -S qwen_caption
python3 qwen_generate_full.py

# 断开: Ctrl+A, D
# 重新连接: screen -r qwen_caption
```

---

## 配置说明

### 核心配置（在 qwen_generate_full.py 顶部）

```python
# 数据集和模型路径
NUSCENES_ROOT = "/root/autodl-fs/nuscenes_tage"
MODEL_PATH    = "/root/autodl-fs/models/qwen2_5-vl-7b-instruct"

# 生成选项
GENERATE_SPLIT = "both"  # "mini_train" | "mini_val" | "both"
LIMIT_FRAMES_PER_SCENE = None  # None=全部 | 数字=测试模式

# 输出路径
OUTPUT_DIR = "../02_caption_template/generated_captions"
```

### 性能优化

如果遇到显存不足（OOM），可以调整：

```python
# 第 85-86 行附近
min_pixels = 256 * 28 * 28   # 减小这个值（如 128 * 28 * 28）
max_pixels = 1024 * 28 * 28  # 减小这个值（如 512 * 28 * 28）
```

---

## 输出检查

### 检查文件生成

```bash
# 查看文件大小
ls -lh ../02_caption_template/generated_captions/

# 检查条目数量
python3 -c "
import json
for split in ['mini_train', 'mini_val']:
    try:
        with open(f'../02_caption_template/generated_captions/nuscenes_v1.0-mini_caption_v2_{split}.json') as f:
            data = json.load(f)
            print(f'{split}: {len(data)} entries')
    except:
        print(f'{split}: not found')
"
```

### 查看示例输出

```bash
python3 -c "
import json
with open('../02_caption_template/generated_captions/nuscenes_v1.0-mini_caption_v2_mini_train.json') as f:
    data = json.load(f)
    first_key = list(data.keys())[0]
    print(f'Key: {first_key}')
    print(json.dumps(data[first_key], indent=2, ensure_ascii=False))
"
```

---

## 预期输出格式

```json
{
  "5aa3c43b7dec7b6df7bbd1f1e4468267|CAM_FRONT|1729334256701500": {
    "environment": "A scene in an open-pit mine area during the day with clear weather.",
    "objects": "Multiple large mining trucks, excavators, and some regular cars are present.",
    "image_description": "The ego vehicle is driving on a dirt road with mining vehicles nearby.",
    "time": "day",
    "weather": "clear"
  }
}
```

---

## 常见问题

### Q1: 显存不足（OOM）
**解决方案**:
1. 减小 `min_pixels` 和 `max_pixels`
2. 使用更小的批处理（代码已经是单张处理）
3. 使用更小的模型或量化版本

### Q2: 速度太慢
**预期速度**: 2-3 秒/图（A10/A100 GPU）
**优化建议**:
1. 确保使用 GPU
2. 检查是否安装了 `flash-attn`（会自动使用）
3. 使用 `torch.compile()` （需要 PyTorch 2.0+）

### Q3: 生成的描述质量不好
**调整 Prompt**: 修改 `PROMPT_JSON` 变量（第 56 行附近）

### Q4: 中断后如何继续
**当前限制**: 脚本不支持断点续传，中断后需要重新开始
**建议**:
- 先测试小规模数据
- 使用 `screen` 或 `tmux` 防止断开连接

---

## 时间估算

| Split | 图片数 | 预计时间（A100） |
|-------|--------|------------------|
| mini_train | ~14,400 | 8-12 小时 |
| mini_val | ~3,600 | 2-3 小时 |
| **合计** | **~18,000** | **10-15 小时** |

*注: 实际时间取决于 GPU 型号和场景数量*

---

## 联系与支持

如有问题，检查：
1. 脚本输出的错误信息
2. GPU 显存使用情况：`nvidia-smi`
3. 输出 JSON 文件是否正常生成

祝使用顺利！
