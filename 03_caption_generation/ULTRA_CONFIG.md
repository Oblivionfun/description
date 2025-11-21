# 🚀 80GB 显存极致优化配置

## 当前状况分析

你的配置：
- **显存总量**: 80GB
- **BATCH_SIZE=8 时使用**: 30GB (仅 37.5%)
- **优化空间**: 还有 50GB 未使用！

## 🎯 推荐配置

### 激进配置（推荐！）

编辑 `qwen_generate_full_ultra.py`:

```python
BATCH_SIZE = 32  # 🔥 提升到 32

# 提高分辨率，充分利用显存
MIN_PIXELS = 1024 * 28 * 28   # 更高质量
MAX_PIXELS = 3072 * 28 * 28   # 更高质量
```

**预期效果**:
- 显存使用: 60-70GB (75-87%)
- 速度: ~0.1-0.2 秒/张
- **总耗时: 1-1.5 小时**（相比原来的 10-15 小时）
- 加速比: **~10-15倍！**

## 📊 BATCH_SIZE 对照表（80GB 显存）

| BATCH_SIZE | 预期显存 | 速度 (秒/张) | 总耗时 | 推荐度 |
|-----------|---------|------------|--------|--------|
| 8 | 30GB | 0.4 | 2小时 | ⭐⭐ |
| 16 | 45GB | 0.25 | 1.5小时 | ⭐⭐⭐ |
| 24 | 55GB | 0.17 | 1.2小时 | ⭐⭐⭐⭐ |
| **32** | **65GB** | **0.12** | **1小时** | ⭐⭐⭐⭐⭐ |
| 40 | 75GB | 0.1 | 0.8小时 | ⭐⭐⭐⭐ (接近上限) |
| 48 | 85GB | OOM ❌ | - | ❌ (太激进) |

## 🔧 快速调整方案

### 方案 1: 直接用超级优化版（推荐）

```bash
cd /root/xingyu/Description/03_caption_generation

# 使用已配置好的超级版本（BATCH_SIZE=32）
python3 qwen_generate_full_ultra.py

# 同时监控显存
# 另开终端运行:
watch -n 1 nvidia-smi
```

### 方案 2: 手动调整 BATCH_SIZE

如果 BATCH_SIZE=32 还没跑满（显存 < 60GB）：

```python
# 编辑 qwen_generate_full_ultra.py
BATCH_SIZE = 40  # 继续增加

# 如果 OOM，降低到 24
BATCH_SIZE = 24
```

### 方案 3: 在线动态测试

```bash
# 1. 先用小数据测试不同 BATCH_SIZE
vim qwen_generate_full_ultra.py
# 设置: LIMIT_FRAMES_PER_SCENE = 10

# 2. 测试 BATCH_SIZE=32
python3 qwen_generate_full_ultra.py
# 观察 nvidia-smi

# 3. 如果显存 < 60GB，修改为 40 再测试
vim qwen_generate_full_ultra.py  # BATCH_SIZE = 40
python3 qwen_generate_full_ultra.py
```

## 📈 预期性能（BATCH_SIZE=32）

### 时间估算

| 数据集 | 图片数 | 批次数 | 耗时 |
|--------|--------|--------|------|
| mini_train | 14,400 | 450 | 0.7-0.9h |
| mini_val | 3,600 | 113 | 0.2-0.3h |
| **合计** | **18,000** | **563** | **~1-1.2h** |

### 与其他版本对比

| 版本 | BATCH_SIZE | 显存使用 | 总耗时 | 加速比 |
|------|-----------|---------|--------|--------|
| 原版 | 1 | 20GB | 10-15h | 1x |
| Batch | 8 | 30GB | 2-2.5h | 5-6x |
| **Ultra** | **32** | **65GB** | **1-1.2h** | **10-12x** |

## 🎮 实战操作

### 完整流程（从零开始）

```bash
# 1. 进入目录
cd /root/xingyu/Description/03_caption_generation

# 2. 快速测试（1分钟）
# 编辑配置
vim qwen_generate_full_ultra.py
# 确保: BATCH_SIZE=32, LIMIT_FRAMES_PER_SCENE=5

# 运行测试
python3 qwen_generate_full_ultra.py

# 3. 另开终端监控
watch -n 1 nvidia-smi

# 4. 观察显存使用
# - 如果 40-50GB: 可以增加到 40
# - 如果 60-70GB: 完美！保持 32
# - 如果 >75GB 或 OOM: 降低到 24

# 5. 完整运行
vim qwen_generate_full_ultra.py
# 设置: LIMIT_FRAMES_PER_SCENE=None, GENERATE_SPLIT="both"

screen -S qwen_ultra
python3 qwen_generate_full_ultra.py
# Ctrl+A, D 断开
```

## 💡 优化技巧

### 为什么 BATCH_SIZE=8 只用了 30GB？

1. **模型本身**: ~10GB（FP16）
2. **单张图片处理**: ~2-3GB
3. **批处理 8 张**: 8 × 2.5GB = 20GB
4. **总计**: 10 + 20 = 30GB

### 如何用满 80GB？

增加 BATCH_SIZE，使公式变为：
```
总显存 = 模型(10GB) + BATCH_SIZE × 单图(2-3GB)
80GB = 10GB + BATCH_SIZE × 2.5GB
BATCH_SIZE = (80-10) / 2.5 ≈ 28-32
```

所以 **BATCH_SIZE=32** 是理论最优值！

## ⚠️ 注意事项

### 可能的问题

1. **OOM (显存溢出)**
   - 降低 BATCH_SIZE: 32 → 24 → 16
   - 或降低分辨率: `MAX_PIXELS = 2048 * 28 * 28`

2. **速度没提升**
   - 检查是否在用正确的脚本（ultra 版本）
   - 检查 BATCH_SIZE 是否真的改了
   - 用 `nvidia-smi` 确认 GPU 在工作

3. **质量下降**
   - 批处理不会影响质量，只影响速度
   - 如果担心，先测试几个场景对比结果

## 🚀 开始跑吧！

**最快方案（1 分钟配置）**:

```bash
cd /root/xingyu/Description/03_caption_generation

# 直接用超级优化版，默认 BATCH_SIZE=32
screen -S qwen_ultra
python3 qwen_generate_full_ultra.py
```

**预计 1 小时后完成所有生成！** 🎉

---

## 📞 问题排查

### 显存检查

```bash
# 实时监控
nvidia-smi dmon -s mu

# 查看详细信息
nvidia-smi

# 如果有 nvtop
nvtop
```

### 脚本检查

```bash
# 确认配置
grep "BATCH_SIZE" qwen_generate_full_ultra.py
grep "MIN_PIXELS\|MAX_PIXELS" qwen_generate_full_ultra.py

# 查看是否在运行正确的脚本
ps aux | grep qwen
```

加油，1 小时搞定！🚀
