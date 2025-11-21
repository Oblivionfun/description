# 批处理优化版本说明

## 🚀 性能提升

### 版本对比

| 特性 | qwen_generate_full.py | qwen_generate_full_batch.py |
|------|----------------------|---------------------------|
| 处理方式 | 逐张处理 | 批量处理 |
| 显存利用 | ~20GB (25%) | ~60-70GB (75-87%) |
| 速度 | 2-3 秒/张 | 0.3-0.5 秒/张 |
| 批处理大小 | 1 | 8 (可调) |
| **预计总时间** | **10-15 小时** | **2-3 小时** |
| 适用场景 | 显存受限 | 显存充足 (40GB+) |

### 速度提升计算

80GB 显存推荐配置：
- **BATCH_SIZE = 8**: ~5-6x 加速
- **BATCH_SIZE = 12**: ~7-8x 加速
- **BATCH_SIZE = 16**: ~8-10x 加速（接近显存上限）

## 📝 使用批处理版本

### 快速开始

```bash
cd /root/xingyu/Description/03_caption_generation

# 1. 测试批处理（推荐先测试）
# 编辑 qwen_generate_full_batch.py:
#   BATCH_SIZE = 8
#   LIMIT_FRAMES_PER_SCENE = 5

python3 qwen_generate_full_batch.py

# 2. 监控显存使用
# 另开一个终端运行:
watch -n 1 nvidia-smi

# 3. 根据显存使用情况调整 BATCH_SIZE
# 如果显存只用了 40GB，可以增加到 12 或 16
```

### 推荐配置（80GB 显存）

```python
# 在 qwen_generate_full_batch.py 中

# 保守配置（安全，~50GB 显存）
BATCH_SIZE = 8

# 激进配置（充分利用，~70GB 显存）
BATCH_SIZE = 16

# 完整生成
GENERATE_SPLIT = "both"
LIMIT_FRAMES_PER_SCENE = None
```

## 🔧 批处理大小调整指南

### 如何选择 BATCH_SIZE？

1. **第一次运行**: 设置 `BATCH_SIZE = 8`
2. **监控显存**: 运行 `nvidia-smi` 查看显存使用
3. **调整策略**:
   - 显存 < 50GB: 增加到 12
   - 显存 < 60GB: 增加到 16
   - 显存 > 75GB 或 OOM: 降低到 6 或 4

### 显存使用估算

```
批处理大小对应显存使用（粗略估算）：
BATCH_SIZE = 4  → ~35GB
BATCH_SIZE = 8  → ~50GB
BATCH_SIZE = 12 → ~65GB
BATCH_SIZE = 16 → ~75GB
```

## ⚡ 主要优化点

### 1. 批量推理
```python
# 旧版本：逐张处理
for img in images:
    result = infer_one(img)

# 新版本：批量处理
results = infer_batch(images[0:8])  # 一次处理 8 张
```

### 2. 提高视觉分辨率
```python
# 充分利用显存，提高图片质量
min_pixels = 512 * 28 * 28   # 从 256 提高到 512
max_pixels = 2048 * 28 * 28  # 从 1024 提高到 2048
```

### 3. 预收集所有任务
```python
# 一次性收集所有图片路径，避免重复遍历
items = collect_batch_items(nusc, scenes, channels, zip_file)
# 然后批量处理
for batch in batches(items, BATCH_SIZE):
    process_batch(batch)
```

## 📊 预期性能（80GB 显存）

### BATCH_SIZE = 8

| 数据集 | 图片数 | 旧版耗时 | 新版耗时 | 加速比 |
|--------|--------|----------|----------|--------|
| mini_train | ~14,400 | 8-12h | 1.5-2h | ~6x |
| mini_val | ~3,600 | 2-3h | 0.5h | ~6x |
| **合计** | **~18,000** | **10-15h** | **2-2.5h** | **~6x** |

### BATCH_SIZE = 16

| 数据集 | 图片数 | 旧版耗时 | 新版耗时 | 加速比 |
|--------|--------|----------|----------|--------|
| mini_train | ~14,400 | 8-12h | 1-1.5h | ~9x |
| mini_val | ~3,600 | 2-3h | 0.3h | ~9x |
| **合计** | **~18,000** | **10-15h** | **1.3-1.8h** | **~9x** |

## 🛠️ 实际操作流程

### Step 1: 小批量测试

```python
# qwen_generate_full_batch.py
BATCH_SIZE = 4  # 先用小批量
GENERATE_SPLIT = "mini_val"  # 先测试小数据集
LIMIT_FRAMES_PER_SCENE = 10
```

运行并监控：
```bash
# 终端 1
python3 qwen_generate_full_batch.py

# 终端 2
watch -n 1 nvidia-smi
```

### Step 2: 增加批量大小

根据显存使用情况，逐步增加：
```python
BATCH_SIZE = 8   # 显存 ~50GB
BATCH_SIZE = 12  # 显存 ~65GB
BATCH_SIZE = 16  # 显存 ~75GB
```

### Step 3: 完整运行

找到最优批量大小后：
```python
BATCH_SIZE = 12  # 你测试出的最优值
GENERATE_SPLIT = "both"
LIMIT_FRAMES_PER_SCENE = None
```

```bash
screen -S qwen_batch
python3 qwen_generate_full_batch.py
# Ctrl+A, D 断开
```

## ⚠️ 注意事项

1. **先小后大**: 先用小 BATCH_SIZE 测试，确认没问题再增大
2. **监控显存**: 随时用 `nvidia-smi` 监控，避免 OOM
3. **留有余量**: 不要把显存用满，留 5-10GB 余量
4. **测试输出**: 运行前先测试几个批次，确认输出格式正确

## 🔍 故障排查

### OOM (Out of Memory)

**症状**: `CUDA out of memory` 错误

**解决**:
```python
# 减小批处理大小
BATCH_SIZE = 4  # 或更小

# 或者减小分辨率
min_pixels = 256 * 28 * 28
max_pixels = 1024 * 28 * 28
```

### 速度没提升

**检查**:
1. 是否真的在用批处理版本？
2. BATCH_SIZE 是否 > 1？
3. GPU 是否被其他任务占用？

**验证**:
```bash
# 查看进程
nvidia-smi

# 查看脚本配置
grep "BATCH_SIZE" qwen_generate_full_batch.py
```

## 📈 性能监控

运行时实时监控：
```bash
# GPU 使用情况
nvidia-smi dmon -s mu

# 更详细的监控
nvtop  # 需要安装: apt install nvtop
```

## 🎯 推荐方案

**对于 80GB 显存**:
1. 测试阶段: `BATCH_SIZE = 8`
2. 生产运行: `BATCH_SIZE = 12-16`（根据测试结果）
3. 预计总时间: **1.5-2.5 小时**（相比原来的 10-15 小时）

祝你跑得飞快！🚀
