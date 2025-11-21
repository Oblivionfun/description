# -*- coding: utf-8 -*-
"""
使用 Qwen2.5-VL-7B-Instruct 生成完整 split（mini_train / mini_val）的图片描述
超级优化版本：充分利用 80GB 显存，极致加速
"""

import os, io, json, base64, tempfile, zipfile
from typing import Dict, Any, List, Optional, Tuple
from tqdm import tqdm
import torch
from PIL import Image

from nuscenes.nuscenes import NuScenes
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration as QwenVL
from qwen_vl_utils import process_vision_info

# ========== 配置区域 ==========
NUSCENES_ROOT = "/root/autodl-fs/nuscenes_tage"
VERSION       = "v1.0-mini"
MODEL_PATH    = "/root/autodl-fs/models/qwen2_5-vl-7b-instruct"

# 选择要生成的 split: "mini_train" 或 "mini_val" 或 "both"
GENERATE_SPLIT = "both"  # "mini_train", "mini_val", 或 "both"

OUTPUT_DIR    = "../02_caption_template/generated_captions"
CAMERAS       = ["CAM_FRONT", "CAM_LEFT"]
KEYFRAME_ONLY = True

# ========== 激进优化配置 ==========
# 80GB 显存激进配置
BATCH_SIZE = 64  # 🔥 从 32 提升到 64！41GB → 预计 70GB

# 提高图片分辨率，充分利用显存
MIN_PIXELS = 1024 * 28 * 28   # 🔥 从 512 提升到 1024
MAX_PIXELS = 3072 * 28 * 28   # 🔥 从 2048 提升到 3072

# 限制每个场景的帧数（用于测试），None 表示全部生成
LIMIT_FRAMES_PER_SCENE = None  # 改为 None 生成全部，或设置如 10 用于测试

# 文件路径
SPLIT_JSON_PATH  = os.path.join(NUSCENES_ROOT, VERSION, "split.json")
SAMPLES_ZIP_PATH = os.path.join(NUSCENES_ROOT, "samples.zip")
# ============================

TIME_SET = {"day", "night", "unknown"}
WEATHER_SET = {"clear", "rainy", "foggy", "overcast", "snowy", "unknown"}

WEATHER_SYNONYM = {
    "sunny":"clear","bright":"clear","clear sky":"clear",
    "cloudy":"overcast","overcast":"overcast",
    "drizzle":"rainy","rain":"rainy","rainy":"rainy","wet":"rainy",
    "snow":"snowy","snowy":"snowy",
    "fog":"foggy","mist":"foggy","haze":"foggy","smog":"foggy"
}

TIME_SYNONYM = {
    "daytime":"day","day":"day",
    "nighttime":"night","night":"night",
    "dawn":"day","dusk":"day","evening":"night","morning":"day"
}

PROMPT_JSON = (
    'You are labeling an autonomous-driving image from a mining area.\n'
    'Return ONLY a valid JSON object with exactly five keys:\n'
    '- "environment": short sentence about weather/lighting and general scene context.\n'
    '- "objects": short sentence listing prominent vehicles (mining trucks, excavators, cars) and static elements.\n'
    '- "image_description": one concise English sentence summarizing what the ego vehicle sees/does.\n'
    '- "time": one of ["day","night","unknown"].\n'
    '- "weather": one of ["clear","rainy","foggy","overcast","snowy","unknown"].\n'
    'English only. No code fences. No extra words.'
)


def try_flash_attn() -> bool:
    try:
        import flash_attn  # noqa:F401
        return True
    except Exception:
        return False


def load_model_and_processor():
    """加载 Qwen 模型和处理器"""
    kwargs = dict(
        device_map="auto",
        dtype=torch.float16,
        attn_implementation="flash_attention_2" if try_flash_attn() else "eager",
        local_files_only=True
    )
    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = QwenVL.from_pretrained(MODEL_PATH, **kwargs)

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] 🔥 ULTRA MODE - Batch size: {BATCH_SIZE}")
    print(f"[INFO] 🔥 High resolution - min_pixels: {MIN_PIXELS}, max_pixels: {MAX_PIXELS}")
    return processor, model, device


def parse_json_str(s: str) -> Dict[str, Any] | None:
    """解析 JSON 字符串"""
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
    if "{" in s and "}" in s:
        s = s[s.find("{"): s.rfind("}")+1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def normalize_time_weather(obj: Dict[str, Any]) -> Dict[str, Any]:
    """标准化时间和天气字段"""
    t = str(obj.get("time","unknown")).strip().lower()
    w = str(obj.get("weather","unknown")).strip().lower()
    t = TIME_SYNONYM.get(t, t)
    w = WEATHER_SYNONYM.get(w, w)
    if t not in TIME_SET:
        t = "unknown"
    if w not in WEATHER_SET:
        w = "unknown"
    obj["time"] = t
    obj["weather"] = w
    return obj


def file_or_zip_uri(nusc: NuScenes, sd_filename: str, zip_file: Optional[zipfile.ZipFile]) -> str:
    """获取图片 URI（文件路径或 base64）"""
    abs_path = os.path.join(nusc.dataroot, sd_filename)
    if os.path.exists(abs_path):
        return "file://" + os.path.abspath(abs_path)

    if zip_file is not None:
        try:
            data = zip_file.read(sd_filename)
            mime = "image/png" if sd_filename.lower().endswith(".png") else "image/jpeg"
            encoded = base64.b64encode(data).decode("utf-8")
            return f"data:{mime};base64,{encoded}"
        except KeyError:
            pass

    raise FileNotFoundError(f"Image not found on disk or zip: {sd_filename}")


@torch.inference_mode()
def infer_batch(
    img_uris: List[str],
    processor,
    model,
    device,
    max_new_tokens=200
) -> List[Dict[str, Any]]:
    """批量推理多张图片"""
    batch_messages = []
    for img_uri in img_uris:
        messages = [{
            "role": "user",
            "content": [
                {"type":"image", "image": img_uri},
                {"type":"text",  "text": PROMPT_JSON},
            ],
        }]
        batch_messages.append(messages)

    # 准备批量输入
    texts = [processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
             for msgs in batch_messages]

    all_image_inputs = []
    all_video_inputs = []
    for msgs in batch_messages:
        image_inputs, video_inputs = process_vision_info(msgs)
        all_image_inputs.extend(image_inputs if image_inputs else [])
        all_video_inputs.extend(video_inputs if video_inputs else [])

    inputs = processor(
        text=texts,
        images=all_image_inputs if all_image_inputs else None,
        videos=all_video_inputs if all_video_inputs else None,
        padding=True,
        return_tensors="pt",
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        eos_token_id=getattr(processor.tokenizer, "eos_token_id", None)
    )

    # 解码每个输出
    results = []
    for i, out in enumerate(outputs):
        gen = out[inputs["input_ids"][i].shape[0]:]
        raw = processor.decode(gen, skip_special_tokens=True).strip()

        obj = parse_json_str(raw) or {}
        obj.setdefault("environment", "A road scene in mining area.")
        obj.setdefault("objects", "Mining vehicles present.")
        obj.setdefault("image_description", "A driving scene in the mining area.")
        obj.setdefault("time", "unknown")
        obj.setdefault("weather", "unknown")

        results.append(normalize_time_weather(obj))

    return results


def load_split_map(nusc: NuScenes) -> Dict[str, List[str]]:
    """加载 split.json 或使用默认 split"""
    if os.path.isfile(SPLIT_JSON_PATH):
        print(f"[INFO] Using custom split.json: {SPLIT_JSON_PATH}")
        with open(SPLIT_JSON_PATH, "r", encoding="utf-8") as f:
            m = json.load(f)
        return {
            "mini_train": m.get("mini_train", []),
            "mini_val": m.get("mini_val", [])
        }

    print("[WARN] No split.json found, using all scenes as mini_train")
    return {
        "mini_train": [s["name"] for s in nusc.scene],
        "mini_val": []
    }


class StreamingJsonWriter:
    """流式写入 JSON 文件"""
    def __init__(self, final_path: str):
        self.final_path = final_path
        self.tmp = tempfile.NamedTemporaryFile("w", delete=False, suffix=".tmp", encoding="utf-8")
        self.first = True
        self.tmp.write("{\n")

    def write(self, key: str, value: Dict[str, Any]):
        if not self.first:
            self.tmp.write(",\n")
        self.first = False
        self.tmp.write(json.dumps(key, ensure_ascii=False))
        self.tmp.write(": ")
        self.tmp.write(json.dumps(value, ensure_ascii=False))

    def close(self):
        self.tmp.write("\n}\n")
        self.tmp.close()
        os.replace(self.tmp.name, self.final_path)


def collect_batch_items(
    nusc: NuScenes,
    scenes: List[dict],
    channels: List[str],
    zip_file: Optional[zipfile.ZipFile]
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """收集所有需要处理的项目"""
    items = []  # (key, img_uri, metadata)

    for scene in scenes:
        scene_token = scene["token"]
        sample_token = scene["first_sample_token"]
        frames_in_scene = 0

        while sample_token:
            sample = nusc.get("sample", sample_token)

            for cam in channels:
                sd_token = sample["data"].get(cam)
                if not sd_token:
                    continue

                sd = nusc.get("sample_data", sd_token)
                if KEYFRAME_ONLY and not sd["is_key_frame"]:
                    continue

                try:
                    img_uri = file_or_zip_uri(nusc, sd["filename"], zip_file)
                    key = f"{scene_token}|{cam}|{sd['timestamp']}"
                    metadata = {
                        "scene_name": scene["name"],
                        "filename": sd["filename"]
                    }
                    items.append((key, img_uri, metadata))
                except Exception as e:
                    print(f"[WARN] Skip {sd['filename']}: {e}")

            frames_in_scene += 1
            if LIMIT_FRAMES_PER_SCENE and frames_in_scene >= LIMIT_FRAMES_PER_SCENE:
                break

            sample_token = sample["next"]

    return items


def process_split(
    nusc: NuScenes,
    split_name: str,
    scene_names: List[str],
    out_path: str,
    channels: List[str],
    zip_file: Optional[zipfile.ZipFile],
    processor,
    model,
    device
):
    """处理一个完整的 split（批处理版本）"""
    print(f"\n{'='*60}")
    print(f"Processing split: {split_name}")
    print(f"Scene count: {len(scene_names)}")
    print(f"Output file: {out_path}")
    print(f"🔥 ULTRA Batch size: {BATCH_SIZE}")
    print(f"{'='*60}\n")

    # 获取实际的场景对象
    scene_name_to_record = {s["name"]: s for s in nusc.scene}
    scenes = [scene_name_to_record[name] for name in scene_names if name in scene_name_to_record]

    if not scenes:
        print(f"[ERROR] No scenes found for split '{split_name}'")
        return

    # 收集所有待处理项目
    print("[INFO] Collecting all images...")
    items = collect_batch_items(nusc, scenes, channels, zip_file)
    total_items = len(items)
    print(f"[INFO] Total images to process: {total_items}")
    print(f"[INFO] Expected batches: {(total_items + BATCH_SIZE - 1) // BATCH_SIZE}")

    if total_items == 0:
        print("[WARN] No items to process")
        return

    writer = StreamingJsonWriter(out_path)
    total_errors = 0

    try:
        # 批量处理
        pbar = tqdm(total=total_items, desc=f"🚀 {split_name}", unit=" imgs", ncols=100)

        for batch_start in range(0, total_items, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total_items)
            batch_items = items[batch_start:batch_end]

            # 提取批次数据
            batch_keys = [item[0] for item in batch_items]
            batch_uris = [item[1] for item in batch_items]
            batch_metadata = [item[2] for item in batch_items]

            try:
                # 批量推理
                batch_results = infer_batch(batch_uris, processor, model, device)

                # 写入结果
                for key, result in zip(batch_keys, batch_results):
                    writer.write(key, result)

            except Exception as e:
                print(f"\n[ERROR] Batch {batch_start}-{batch_end} failed: {e}")
                # 逐个处理失败的批次
                for key in batch_keys:
                    error_obj = {
                        "environment": "Error processing image",
                        "objects": f"Error: {str(e)[:50]}",
                        "image_description": "Error during inference",
                        "time": "unknown",
                        "weather": "unknown"
                    }
                    writer.write(key, error_obj)
                    total_errors += 1

            pbar.update(len(batch_items))

        pbar.close()

    finally:
        writer.close()

    print(f"\n[DONE] {split_name}")
    print(f"  Total images: {total_items}")
    print(f"  Errors: {total_errors}")
    print(f"  Saved to: {out_path}")


if __name__ == "__main__":
    print("="*60)
    print("🔥 Qwen2.5-VL ULTRA MODE - Maximum Performance!")
    print("="*60)

    # 检查配置
    if LIMIT_FRAMES_PER_SCENE:
        print(f"\n[WARN] LIMIT_FRAMES_PER_SCENE = {LIMIT_FRAMES_PER_SCENE} (测试模式)")
        print("[WARN] 设置为 None 以生成完整数据集")

    print(f"\n[INFO] 🔥 Ultra Batch size: {BATCH_SIZE}")
    print(f"[INFO] 🔥 Expected speedup: ~{BATCH_SIZE}x compared to sequential processing")

    # 初始化
    print("\n[INFO] Initializing nuScenes...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    nusc = NuScenes(version=VERSION, dataroot=NUSCENES_ROOT, verbose=False)

    # 打开 ZIP
    zip_f = None
    if os.path.isfile(SAMPLES_ZIP_PATH):
        try:
            zip_f = zipfile.ZipFile(SAMPLES_ZIP_PATH, "r")
            print(f"[INFO] Using ZIP for images: {SAMPLES_ZIP_PATH}")
        except Exception as e:
            print(f"[WARN] Failed to open ZIP ({e}), using filesystem")

    # 加载模型
    PROCESSOR, MODEL, DEVICE = load_model_and_processor()

    # 显示 GPU 信息
    if torch.cuda.is_available():
        print(f"\n[INFO] GPU: {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[INFO] Total VRAM: {total_mem:.1f} GB")
        print(f"[INFO] 🎯 Target VRAM usage: 60-70 GB")

    # 加载 split
    split_map = load_split_map(nusc)

    # 处理 split
    splits_to_process = []
    if GENERATE_SPLIT == "both":
        splits_to_process = [("mini_train", split_map["mini_train"]), ("mini_val", split_map["mini_val"])]
    elif GENERATE_SPLIT == "mini_train":
        splits_to_process = [("mini_train", split_map["mini_train"])]
    elif GENERATE_SPLIT == "mini_val":
        splits_to_process = [("mini_val", split_map["mini_val"])]
    else:
        raise ValueError(f"Invalid GENERATE_SPLIT: {GENERATE_SPLIT}")

    import time
    start_time = time.time()

    for split_name, scene_names in splits_to_process:
        if not scene_names:
            print(f"\n[WARN] Skipping empty split: {split_name}")
            continue

        out_path = os.path.join(OUTPUT_DIR, f"nuscenes_{VERSION}_caption_v2_{split_name}.json")
        process_split(nusc, split_name, scene_names, out_path, CAMERAS, zip_f, PROCESSOR, MODEL, DEVICE)

    if zip_f:
        zip_f.close()

    elapsed = time.time() - start_time
    print("\n" + "="*60)
    print("🎉 All tasks completed!")
    print(f"⏱️  Total time: {elapsed/3600:.2f} hours ({elapsed/60:.1f} minutes)")
    print("="*60)
