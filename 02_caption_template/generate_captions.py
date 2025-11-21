import os
import json
from tqdm import tqdm
from nuscenes.nuscenes import NuScenes
import math
# from nuscenes.utils import splits # (不再需要)

# ===============================================================================
# 1. 配置區域：請根據您的實際情況修改
# ===============================================================================
# 您的 nuScenes-mini 格式數據集的根目錄
NUSCENES_DATA_ROOT = '/root/autodl-fs/nuscenes_tage'

# nuScenes 版本，通常是 'v1.0-mini'
NUSCENES_VERSION = 'v1.0-mini'

# <<< MODIFIED: 指定您的自定義 split.json 文件路徑 >>>
SPLIT_FILE_PATH = '/root/autodl-fs/nuscenes_tage/v1.0-mini/split.json'

# 生成的 .json 檔案將儲存在這個目錄
OUTPUT_DIR = './generated_captions'

# 相機通道列表
CAMERA_CHANNELS = [
    'CAM_FRONT', 
    'CAM_LEFT'
]
# ===============================================================================


def generate_caption_data(nusc: NuScenes, scenes_for_split: list, split_name: str):
    """
    為指定數據集劃分生成主內容的 caption.json 檔案所需數據。
    (此函數內部邏輯保持不變)
    """
    print(f"\n======== Starting to generate main caption data for '{split_name}' ========")
    caption_dict = {}

    for scene in tqdm(scenes_for_split, desc=f"Iterating scenes in {split_name}"):
        scene_token = scene['token']
        
        current_sample_token = scene['first_sample_token']
        while current_sample_token:
            sample_record = nusc.get('sample', current_sample_token)
            
            for channel in CAMERA_CHANNELS:
                if channel not in sample_record['data']:
                    continue
                
                sample_data_token = sample_record['data'][channel]
                sample_data_record = nusc.get('sample_data', sample_data_token)
                timestamp = sample_data_record['timestamp']

                # 建立 key，格式: "scene_token|camera_channel|timestamp"
                key = f"{scene_token}|{channel}|{timestamp}"

                caption_value = {
                    "environment": "A scene in an open-pit mine area during the day with clear weather, the ground is mainly dirt or gravel roads.",
                    "objects": "The scene contains multiple large mining trucks, excavators, and some regular cars.",
                    "image_description": "The ego vehicle is driving on a dirt road in the mining area, with other mining trucks and vehicles nearby.",
                    "time": "day",
                    "weather": "clear"
                }
                
                caption_dict[key] = caption_value

            current_sample_token = sample_record['next']
            
    return caption_dict


if __name__ == "__main__":
    print("Initializing nuScenes devkit...")
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=NUSCENES_DATA_ROOT, verbose=False)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # --- MODIFIED: 加載您提供的自定義 split.json 文件 ---
    
    print(f"Loading custom split file from: {SPLIT_FILE_PATH}")
    try:
        with open(SPLIT_FILE_PATH, 'r', encoding='utf-8') as f:
            custom_splits = json.load(f)
    except FileNotFoundError:
        print(f"Error: Split file not found at {SPLIT_FILE_PATH}")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {SPLIT_FILE_PATH}")
        exit(1)

    # 1. 獲取 'mini_train' 和 'mini_val' 的場景 *名稱* 列表
    train_scene_names = custom_splits.get('mini_train', [])
    val_scene_names = custom_splits.get('mini_val', [])
    
    if not train_scene_names or not val_scene_names:
        print(f"Error: 'mini_train' or 'mini_val' key not found in {SPLIT_FILE_PATH}")
        exit(1)

    # 2. 創建一個從場景名稱到 nusc 場景記錄的映射，以提高查找效率
    scene_name_to_record_map = {scene['name']: scene for scene in nusc.scene}

    # 3. 根據名稱列表，從 nusc.scene 中獲取實際的場景記錄
    train_scenes = []
    for name in train_scene_names:
        if name in scene_name_to_record_map:
            train_scenes.append(scene_name_to_record_map[name])
        else:
            print(f"Warning: Scene name '{name}' from split file not found in nusc.scene.")
            
    val_scenes = []
    for name in val_scene_names:
        if name in scene_name_to_record_map:
            val_scenes.append(scene_name_to_record_map[name])
        else:
            print(f"Warning: Scene name '{name}' from split file not found in nusc.scene.")

    print(f"Found {len(train_scenes)} scenes for 'mini_train' and {len(val_scenes)} scenes for 'mini_val'.")
    
    # 4. 創建要處理的任務
    splits_to_process = [
        ('mini_train', train_scenes),
        ('mini_val', val_scenes)
    ]
    
    # 5. 循環處理每個劃分
    for split_name, scenes_list in splits_to_process:
        if not scenes_list:
            print(f"Warning: No scenes to process for split '{split_name}'. Skipping.")
            continue

        # 輸出檔名現在將匹配您的 split 名稱 (mini_train, mini_val)
        output_filename = f"nuscenes_{NUSCENES_VERSION}_caption_v2_{split_name}.json"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # 為這個劃分生成數據
        generated_data = generate_caption_data(nusc, scenes_list, split_name)
        
        # 儲存到 JSON 檔案
        print(f"Saving data to: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(generated_data, f)
            
        print(f"Successfully generated file: {output_filename}")

    print("\nAll tasks completed!")