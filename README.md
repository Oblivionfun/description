# NuScenes Description Generation Project

本项目用于从 nuScenes 数据集生成场景数据和文本描述。

## 目录结构

```
Description/
├── 01_scene_data/                    # 单个场景的完整数据导出
│   ├── make_preview_manifest_from_nuscenes.py   # 生成脚本
│   └── preview_export1023/           # 导出的场景数据
│       ├── data.json                 # 场景元数据（相机参数、ego pose等）
│       ├── CAM_FRONT/
│       │   ├── rgb/                  # RGB 图片
│       │   └── 3dbox/                # 3D 边界框可视化
│       └── CAM_LEFT/
│           ├── rgb/
│           └── 3dbox/
│
├── 02_caption_template/              # 全场景文本描述模板生成
│   ├── generate_captions.py          # 生成默认模板描述
│   └── generated_captions/
│       ├── nuscenes_v1.0-mini_caption_v2_mini_train.json
│       └── nuscenes_v1.0-mini_caption_v2_mini_val.json
│
└── 03_caption_generation/            # 使用 API 生成真实图片描述
    ├── openai_generate.py            # OpenAI GPT-4o Vision API
    └── qwen_generate.py              # Qwen 本地模型

```

## 使用说明

### 1. 生成单个场景数据（01_scene_data）

用于导出一个完整场景的 RGB 图片、3D 边界框和元数据：

```bash
cd 01_scene_data
python3 make_preview_manifest_from_nuscenes.py
```

**输出文件：**
- `preview_export1023/data.json`：包含相机内参、外参、ego pose 等
- `preview_export1023/CAM_*/rgb/`：RGB 图片
- `preview_export1023/CAM_*/3dbox/`：3D 边界框可视化

### 2. 生成文本描述模板（02_caption_template）

为所有场景生成默认的文本描述模板：

```bash
cd 02_caption_template
python3 generate_captions.py
```

**输出格式：**
```json
{
  "scene_token|CAM_FRONT|timestamp": {
    "environment": "场景环境描述",
    "objects": "物体列表",
    "image_description": "图片描述",
    "time": "时间（day/night）",
    "weather": "天气"
  }
}
```

### 3. 生成真实图片描述（03_caption_generation）

使用 AI 模型为图片生成真实的文本描述：

**OpenAI API:**
```bash
cd 03_caption_generation
python3 openai_generate.py
```

**Qwen 本地模型:**
```bash
cd 03_caption_generation
python3 qwen_generate.py
```

## 核心文件说明

| 文件 | 用途 |
|------|------|
| `01_scene_data/make_preview_manifest_from_nuscenes.py` | 从 nuScenes 数据集导出单个场景的完整数据 |
| `02_caption_template/generate_captions.py` | 生成所有场景的默认描述模板 |
| `03_caption_generation/openai_generate.py` | 使用 OpenAI Vision API 生成真实描述 |
| `03_caption_generation/qwen_generate.py` | 使用 Qwen 模型生成真实描述 |

## 数据集路径配置

数据集路径位于：`/root/autodl-fs/nuscenes_tage`

如需修改，请编辑各脚本中的 `NUSCENES_DATA_ROOT` 变量。
