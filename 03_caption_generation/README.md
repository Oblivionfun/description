# Caption Generation Scripts

## 文件说明

### qwen_generate_full.py
**用途**: 使用 Qwen2.5-VL-7B 模型生成完整的 mini_train.json 和 mini_val.json

**输出格式**:
```json
{
  "scene_token|CAM_FRONT|timestamp": {
    "environment": "场景环境描述",
    "objects": "物体列表",
    "image_description": "图片描述",
    "time": "day/night/unknown",
    "weather": "clear/rainy/foggy/overcast/snowy/unknown"
  }
}
```

## 使用方法

### 1. 测试模式（推荐先测试）

编辑 `qwen_generate_full.py` 的配置：

```python
GENERATE_SPLIT = "mini_train"  # 只生成 mini_train
LIMIT_FRAMES_PER_SCENE = 10    # 每个场景只处理 10 帧
```

运行测试：
```bash
cd /root/xingyu/Description/03_caption_generation
python3 qwen_generate_full.py
```

### 2. 完整生成模式

确认测试无误后，修改配置：

```python
GENERATE_SPLIT = "both"        # 生成 mini_train 和 mini_val
LIMIT_FRAMES_PER_SCENE = None  # 处理所有帧
```

运行完整生成：
```bash
cd /root/xingyu/Description/03_caption_generation
python3 qwen_generate_full.py
```

## 配置说明

### 核心配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `NUSCENES_ROOT` | nuScenes 数据集路径 | `/root/autodl-fs/nuscenes_tage` |
| `MODEL_PATH` | Qwen 模型路径 | `/root/autodl-fs/models/qwen2_5-vl-7b-instruct` |
| `GENERATE_SPLIT` | 生成哪个 split | `"both"` |
| `LIMIT_FRAMES_PER_SCENE` | 每个场景帧数限制 | `None` |
| `OUTPUT_DIR` | 输出目录 | `../02_caption_template/generated_captions` |

### GENERATE_SPLIT 选项

- `"mini_train"`: 只生成 mini_train.json
- `"mini_val"`: 只生成 mini_val.json
- `"both"`: 同时生成两个文件

### LIMIT_FRAMES_PER_SCENE

- `None`: 生成所有帧（完整数据集）
- `10`: 每个场景只生成 10 帧（测试用）
- 其他数字: 自定义限制

## 输出文件

生成的文件将保存到：
- `/root/xingyu/Description/02_caption_template/generated_captions/nuscenes_v1.0-mini_caption_v2_mini_train.json`
- `/root/xingyu/Description/02_caption_template/generated_captions/nuscenes_v1.0-mini_caption_v2_mini_val.json`

## 性能估算

假设数据集规模：
- mini_train: ~120 个场景 × ~60 帧 × 2 相机 = ~14,400 张图片
- mini_val: ~30 个场景 × ~60 帧 × 2 相机 = ~3,600 张图片

推理速度（取决于 GPU）：
- 使用 A10/A100: ~2-3 秒/图
- 总耗时估算:
  - mini_train: ~8-12 小时
  - mini_val: ~2-3 小时
  - 合计: ~10-15 小时

## 注意事项

1. **先运行测试模式** - 确保模型加载正常，推理结果符合预期
2. **检查 GPU 显存** - 确保有足够显存（推荐 16GB+）
3. **断点续传** - 脚本使用流式写入，中断后需要重新开始
4. **磁盘空间** - 确保有足够空间存储输出 JSON（每个文件约 5-10MB）

## 错误处理

脚本会自动处理错误：
- 图片加载失败: 写入错误信息到 JSON
- 推理失败: 使用默认值填充
- 所有错误会在控制台显示并计数

## 监控进度

脚本会显示：
- 当前处理的场景名称
- 进度条（每个场景）
- 已处理帧数
- 错误数量

示例输出：
```
[1/120] Processing scene: scene-0001
  scene-0001: 100%|████████████| 60/60 [02:45<00:00,  2.75s/samples]
```
