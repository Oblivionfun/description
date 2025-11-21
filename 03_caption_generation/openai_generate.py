#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 OpenAI API 生成图片描述 - 简化版
直接处理 preview_export1023 的数据
"""
import os
import json
import base64
import time
from typing import Dict, Any
from tqdm import tqdm
from openai import OpenAI

# ================== 配置 ==================
# API 配置 (使用 nengyongai - 测试成功)
API_KEY = "sk-IIvpMBmeRZhCHqLtK0OSjlrDLxr84zUjA8n8TTUH5DyNnDbm"
BASE_URL = "https://ai.nengyongai.cn/v1"

# 模型选择
MODEL = "gpt-4o"  # 推荐: gpt-4o (快且便宜), gpt-4o-mini (更便宜), gpt-4-vision-preview (旧版)

# 数据路径
DATA_JSON = "../01_data_preparation/preview_export1023/data.json"
IMAGE_BASE = "../01_data_preparation/preview_export1023"

# 输出路径
OUTPUT_FILE = "./generated_captions/captions.json"

# API 调用参数
DELAY = 0.5  # 请求间隔（秒）
DETAIL = "auto"  # 图片细节: "auto", "low", "high"
# ==========================================

PROMPT = """Label this autonomous driving image from a mining area.
Return ONLY a JSON object with these 5 keys:
{
  "environment": "Short sentence about scene context, weather, lighting",
  "objects": "List prominent vehicles and objects",
  "image_description": "What the ego vehicle sees/does",
  "time": "day, night, or unknown",
  "weather": "clear, rainy, foggy, overcast, snowy, or unknown"
}
No markdown, no extra text, just the JSON."""


def encode_image(path: str) -> str:
    """编码图片为 base64"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def call_api(client: OpenAI, image_path: str) -> Dict[str, Any]:
    """调用 OpenAI Vision API"""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{encode_image(image_path)}",
                            "detail": DETAIL
                        }
                    },
                    {"type": "text", "text": PROMPT}
                ]
            }],
            max_tokens=300,
            temperature=0.0
        )

        # 解析返回的 JSON
        content = response.choices[0].message.content.strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json", "", 1).strip()
        if "{" in content and "}" in content:
            content = content[content.find("{"):content.rfind("}") + 1]

        result = json.loads(content)

        # 如果 objects 是数组，转换为字符串
        if isinstance(result.get("objects"), list):
            result["objects"] = ", ".join(result["objects"])

        # 确保所有字段存在
        result.setdefault("environment", "Unknown")
        result.setdefault("objects", "Unknown")
        result.setdefault("image_description", "Unknown")
        result.setdefault("time", "unknown")
        result.setdefault("weather", "unknown")

        return result

    except Exception as e:
        print(f"  Error: {e}")
        return {
            "environment": f"[ERROR: {str(e)[:50]}]",
            "objects": "[ERROR]",
            "image_description": "[ERROR]",
            "time": "unknown",
            "weather": "unknown"
        }


def main():
    if not API_KEY:
        print("ERROR: Please set API_KEY in the script")
        return

    # 初始化客户端
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # 加载数据
    print(f"Loading: {DATA_JSON}")
    with open(DATA_JSON, 'r') as f:
        data = json.load(f)

    print(f"Total entries: {len(data)}")
    print(f"Model: {MODEL}")
    print(f"Output: {OUTPUT_FILE}\n")

    # 结果字典
    results = {}
    processed = 0

    # 处理每个条目
    for entry_idx, entry_value in tqdm(data.items(), desc="Processing"):
        timestamp = entry_value.get('timestamp')
        if not timestamp:
            continue

        for camera in ['CAM_FRONT', 'CAM_LEFT']:
            cam_info = entry_value.get('camera_infos', {}).get(camera)
            if not cam_info:
                continue

            # 获取图片路径
            rgb_path = cam_info.get('rgb')
            if not rgb_path:
                continue

            image_path = os.path.join(IMAGE_BASE, rgb_path)
            if not os.path.exists(image_path):
                print(f"  Missing: {image_path}")
                continue

            # 调用 API
            caption = call_api(client, image_path)

            # 构建 key: scene_token|camera|timestamp_in_microseconds
            # 使用 timestamp 转换为微秒
            timestamp_us = int(timestamp * 1_000_000)
            # scene_token 暂时用 "preview" 代替，可以后续修改
            key = f"preview_scene|{camera}|{timestamp_us}"

            results[key] = caption
            processed += 1

            # 延迟避免速率限制
            time.sleep(DELAY)

    # 保存结果
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone! Processed {processed} images")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
