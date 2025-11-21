# -*- coding: utf-8 -*-
"""
只跑 1 个场景的 Qwen2.5-VL-7B-Instruct 离线描述生成：
- 优先使用 <NUSCENES_ROOT>/<VERSION>/split.json；找不到则回退官方 mini_val / mini_train 列表
- 默认从 mini_val 里选到的第 1 个场景；也可手动指定场景名
- 图片：磁盘存在走 file://；否则自动从 samples.zip 里读并转 base64 data URI
- 输出：{ "scene_token|CAM|timestamp": {...5字段...}, ... }
"""

import os, io, json, base64, tempfile, zipfile
from typing import Dict, Any, List, Tuple, Optional
from tqdm import tqdm
import torch
from PIL import Image

from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits as nusc_splits
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration as QwenVL
from qwen_vl_utils import process_vision_info

# ========== 必改路径 ==========
NUSCENES_ROOT = "/root/autodl-fs/nuscenes_tage"
VERSION       = "v1.0-mini"
MODEL_PATH    = "/root/autodl-fs/models/qwen2_5-vl-7b-instruct"
# ============================

OUTPUT_DIR   = "./generated_captions"
CAMERAS      = ["CAM_FRONT", "CAM_LEFT"]   # 全大写
KEYFRAME_ONLY = True
LIMIT_FRAMES_PER_SCENE = 10             # 例如 40；None 不限

# “只跑一个场景”的选择策略：
SELECT_SPLIT  = "mini_train"                 # 从哪个 split 里选：mini_val 或 mini_train
SELECT_NAME   = None                       # 指定场景名；None = 自动选该 split 匹配到的第 1 个

# split.json 缺省位置 / 样本 zip
SPLIT_JSON_PATH  = os.path.join(NUSCENES_ROOT, VERSION, "split.json")
SAMPLES_ZIP_PATH = os.path.join(NUSCENES_ROOT, "samples.zip")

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
    'You are labeling an autonomous-driving image.\n'
    'Return ONLY a valid JSON object with exactly five keys:\n'
    '- "environment": short sentence about weather/lighting and general scene context.\n'
    '- "objects": short sentence listing prominent road users and static elements.\n'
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
    kwargs = dict(
        device_map="auto",
        dtype=torch.float16,
        attn_implementation="flash_attention_2" if try_flash_attn() else "eager",
        local_files_only=True
    )
    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = QwenVL.from_pretrained(MODEL_PATH, **kwargs)

    # 合理的视觉 token 预算（更快/更省显存）
    min_pixels = 256 * 28 * 28
    max_pixels = 1024 * 28 * 28
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
        min_pixels=min_pixels,
        max_pixels=max_pixels
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model, device

def parse_json_str(s: str) -> Dict[str, Any] | None:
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
    t = str(obj.get("time","unknown")).strip().lower()
    w = str(obj.get("weather","unknown")).strip().lower()
    t = TIME_SYNONYM.get(t, t)
    w = WEATHER_SYNONYM.get(w, w)
    if t not in TIME_SET: t = "unknown"
    if w not in WEATHER_SET: w = "unknown"
    obj["time"] = t
    obj["weather"] = w
    return obj

def file_or_zip_uri(nusc: NuScenes, sd_filename: str, zip_file: Optional[zipfile.ZipFile]) -> str:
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
def infer_one(img_uri: str, processor, model, device, max_new_tokens=160) -> Dict[str, Any]:
    from transformers import GenerationConfig
    messages = [{
        "role": "user",
        "content": [
            {"type":"image", "image": img_uri},
            {"type":"text",  "text": PROMPT_JSON},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        eos_token_id=getattr(processor.tokenizer, "eos_token_id", None)
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    raw = processor.decode(gen, skip_special_tokens=True).strip()
    obj = parse_json_str(raw) or {}
    obj.setdefault("environment", "A road scene.")
    obj.setdefault("objects", "Vehicles present.")
    obj.setdefault("image_description", "A driving scene.")
    obj.setdefault("time", "unknown")
    obj.setdefault("weather", "unknown")
    return normalize_time_weather(obj)

def load_split_map(nusc: NuScenes) -> Dict[str, List[str]]:
    if os.path.isfile(SPLIT_JSON_PATH):
        print(f"[INFO] Using custom split.json: {SPLIT_JSON_PATH}")
        with open(SPLIT_JSON_PATH, "r", encoding="utf-8") as f:
            m = json.load(f)
        return {
            "mini_train": m.get("mini_train", []),
            "mini_val": m.get("mini_val", [])
        }
    print("[INFO] No split.json found, fallback to official splits.")
    return nusc_splits.create_splits_scenes()

def choose_one_scene(nusc: NuScenes, split_map: Dict[str, List[str]], split_name: str, scene_name: Optional[str]):
    dataset_names = {s["name"] for s in nusc.scene}
    request_names = list(split_map.get(split_name, []))
    candidates = [s for s in nusc.scene if s["name"] in request_names] if request_names else list(nusc.scene)

    if scene_name:
        chosen = [s for s in candidates if s["name"] == scene_name]
        if not chosen:
            raise RuntimeError(f"指定场景名未匹配：{scene_name}")
        return chosen[0]

    if not candidates:
        raise RuntimeError(f"split '{split_name}' 没有匹配到任何场景。检查 split.json 与数据集 scene 名称是否一致。")
    return candidates[0]

class StreamingJsonWriter:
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

def process_one_scene(nusc: NuScenes, scene: dict, out_path: str, channels: List[str], zip_file: Optional[zipfile.ZipFile]):
    writer = StreamingJsonWriter(out_path)
    frames_done = 0
    try:
        scene_token = scene["token"]
        sample_token = scene["first_sample_token"]
        pbar = tqdm(desc=f"[{scene['name']}] samples", total=None)
        while sample_token:
            sample = nusc.get("sample", sample_token)
            wrote_any = False
            for cam in channels:
                sd_token = sample["data"].get(cam)
                if not sd_token:
                    continue
                sd = nusc.get("sample_data", sd_token)
                if KEYFRAME_ONLY and not sd["is_key_frame"]:
                    continue
                try:
                    img_uri = file_or_zip_uri(nusc, sd["filename"], zip_file)
                    obj = infer_one(img_uri, PROCESSOR, MODEL, DEVICE)
                except Exception as e:
                    obj = {
                        "environment":"[ERROR]",
                        "objects": f"[ERROR] {e}",
                        "image_description":"[ERROR]",
                        "time":"unknown","weather":"unknown"
                    }
                key = f"{scene_token}|{cam}|{sd['timestamp']}"
                writer.write(key, obj)
                wrote_any = True

            if wrote_any:
                frames_done += 1
                pbar.update(1)
                if LIMIT_FRAMES_PER_SCENE and frames_done >= LIMIT_FRAMES_PER_SCENE:
                    break
            sample_token = sample["next"]
        pbar.close()
    finally:
        writer.close()

if __name__ == "__main__":
    print("[INFO] Initializing nuScenes...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    nusc = NuScenes(version=VERSION, dataroot=NUSCENES_ROOT, verbose=False)

    # 尝试打开 zip
    zip_f = None
    if os.path.isfile(SAMPLES_ZIP_PATH):
        try:
            zip_f = zipfile.ZipFile(SAMPLES_ZIP_PATH, "r")
            print(f"[INFO] Using ZIP for images: {SAMPLES_ZIP_PATH}")
        except Exception as e:
            print(f"[WARN] Open ZIP failed ({e}), will read images from filesystem).")

    PROCESSOR, MODEL, DEVICE = load_model_and_processor()

    split_map = load_split_map(nusc)
    scene = choose_one_scene(nusc, split_map, SELECT_SPLIT, SELECT_NAME)
    print(f"[INFO] Selected scene: {scene['name']} (token={scene['token']}) from {SELECT_SPLIT}")

    out_path = os.path.join(OUTPUT_DIR, f"nuscenes_{VERSION}_caption_v2_{scene['name']}.json")
    print(f"[INFO] Channels: {CAMERAS}")
    print(f"[INFO] Output  : {out_path}")
    process_one_scene(nusc, scene, out_path, CAMERAS, zip_f)
    print(f"[DONE] one scene -> {out_path}")

    if zip_f: zip_f.close()
