# -*- coding: utf-8 -*-
import os, json, math
import zipfile  # <<< MODIFIED: 导入 zipfile
import io       # <<< MODIFIED: 导入 io 用于内存读取
from pyquaternion import Quaternion
import numpy as np

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points, BoxVisibility
from PIL import Image, ImageDraw

# ========= 配置（按需修改） =========
NUSCENES_ROOT = "/root/autodl-fs/nuscenes_tage"
VERSION = "v1.0-mini"
SCENE_NAME = None

SENSOR_CHANNELS = ["CAM_FRONT", "CAM_LEFT"]
NUM_INPUT_FRAMES = 3
KEYFRAME_ONLY = True
LIMIT_FRAMES = None
OUTPUT_DIR = "../01_data_preparation/preview_export1023"
OUTPUT_JSON_NAME = "data.json"

# --- MODIFIED: 定义 Zip 文件的路径 ---
ZIP_FILE_PATH = os.path.join(NUSCENES_ROOT, "samples.zip")

# 3D box 渲染配置
BOX_SUBDIR_ROOT = ""
BOX_LINE_WIDTH = 2
BOX_VIS_LEVEL = BoxVisibility.ANY

CATEGORY_COLORS = {
    "human.pedestrian.adult": (255, 0, 0),
    "vehicle.car": (0, 0, 255),
    "vehicle.bicycle": (0, 255, 0),
    "movable_object.trafficcone": (255, 165, 0),
}
DEFAULT_COLOR = (255, 255, 255)

# ========= 工具函数 =========
def pose_to_matrix(trans, rot):
    q = Quaternion(rot)
    R = q.rotation_matrix
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3,  3] = np.array(trans, dtype=np.float32)
    return T

def ensure_rel(path_abs, base_dir):
    path_abs = os.path.abspath(path_abs)
    base_dir = os.path.abspath(base_dir)
    return os.path.relpath(path_abs, base_dir).replace("\\", "/")

def render_3dbox_to_image(nusc, sd_token, width, height, out_path):
    _, boxes, camera_intrinsic = nusc.get_sample_data(sd_token, box_vis_level=BOX_VIS_LEVEL)
    K = np.array(camera_intrinsic, dtype=np.float32)
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

    for box in boxes:
        category_name = box.name
        color = CATEGORY_COLORS.get(category_name, DEFAULT_COLOR)
        corners_3d = box.corners()
        corners_2d = view_points(corners_3d, K, normalize=True)
        pts = [(float(corners_2d[0, i]), float(corners_2d[1, i])) for i in range(8)]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
            continue
        for a, b in edges:
            draw.line([pts[a], pts[b]], fill=color, width=BOX_LINE_WIDTH)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)

# ========= 主逻辑 =========
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    nusc = NuScenes(version=VERSION, dataroot=NUSCENES_ROOT, verbose=True)

    # --- MODIFIED: 打开 Zip 文件 ---
    if not os.path.exists(ZIP_FILE_PATH):
        print(f"错误: 找不到压缩包: {ZIP_FILE_PATH}")
        return
    try:
        zip_file = zipfile.ZipFile(ZIP_FILE_PATH, 'r')
    except zipfile.BadZipFile:
        print(f"错误: {ZIP_FILE_PATH} 不是一个有效的 zip 文件。")
        return
    print(f"已打开压缩包: {ZIP_FILE_PATH}")
    # --- --------------------- ---
    
    scene = None
    for s in nusc.scene:
        if SCENE_NAME is None or s["name"] == SCENE_NAME:
            scene = s
            break
    if scene is None:
        zip_file.close() # 关闭文件
        raise RuntimeError("找不到指定 scene")

    token = scene["first_sample_token"]
    samples = []
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]

    manifest = {}
    count = 0
    for sample in samples:
        sample_description = sample.get("description", "")
        sd_per_cam = {}
        all_key = True
        timestamp_sec = None
        ego_pose_mat = None

        for cam in SENSOR_CHANNELS:
            sd_token = sample["data"].get(cam)
            if sd_token is None:
                print(f"警告: 在 sample 中未找到 {cam}。")
                continue 
            sd = nusc.get("sample_data", sd_token)
            if KEYFRAME_ONLY and not sd["is_key_frame"]:
                all_key = False
                break
            if timestamp_sec is None:
                timestamp_sec = sd["timestamp"] / 1e6
                ego_pose = nusc.get("ego_pose", sd["ego_pose_token"])
                ego_pose_mat = pose_to_matrix(ego_pose["translation"], ego_pose["rotation"])
            calib = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            extrin_mat = pose_to_matrix(calib["translation"], calib["rotation"])
            intrin = calib.get("camera_intrinsic", None)
            sd_per_cam[cam] = dict(
                sd_token=sd_token,
                filename=sd["filename"], # 这是 zip 内部路径
                width=sd.get("width"),
                height=sd.get("height"),
                intrin=intrin,
                extrin=extrin_mat.tolist(),
                image_description=sample_description,
                original_cam_name=cam
            )
        if not sd_per_cam or (KEYFRAME_ONLY and not all_key) or timestamp_sec is None:
            continue

        frame = dict(
            timestamp=float(timestamp_sec),
            ego_pose=ego_pose_mat.tolist(),
            camera_infos={}
        )

        for cam, info in sd_per_cam.items():
            ts = frame["timestamp"]
            ts_str = f"{ts}"
            if ts_str == "0.0": ts_str = "0"
            elif math.isclose(ts, 0.0833, abs_tol=1e-4): ts_str = "0.0833"
            elif math.isclose(ts, 0.2499, abs_tol=1e-4): ts_str = "0.2499"
            base_filename = f"{ts_str}.png"

            # Always write rgb path for all frames
            rgb_rel = os.path.join(cam, "rgb", base_filename).replace("\\", "/")

            box_abs = os.path.join(OUTPUT_DIR, cam, "3dbox", base_filename)
            box_rel = ensure_rel(box_abs, OUTPUT_DIR)
            hdmap_rel = None

            # --- MODIFIED: 从 Zip 文件中读取宽高 ---
            W, H = info["width"], info["height"]
            if W is None or H is None:
                try:
                    # info["filename"] 是 'samples/CAM_FRONT/...'
                    image_data = zip_file.read(info["filename"])
                    # 从内存中读取图像
                    with Image.open(io.BytesIO(image_data)) as im:
                        W, H = im.size
                except Exception as e:
                    print(f"警告: 无法从 zip 读取 {info['filename']} 的宽高. 错误: {e}")
                    W, H = 1600, 900  # 兜底
            # --- ------------------------------- ---

            render_3dbox_to_image(nusc, info["sd_token"], W, H, box_abs)

            frame["camera_infos"][cam] = {
                "rgb": rgb_rel,
                "image_description": info["image_description"],
                "intrin": info["intrin"],
                "extrin": info["extrin"],
                "hdmap": hdmap_rel,
                "3dbox": box_rel
            }

        manifest[str(count)] = frame
        count += 1
        if LIMIT_FRAMES is not None and count >= LIMIT_FRAMES:
            break

    # --- MODIFIED: 关闭 Zip 文件 ---
    zip_file.close()
    # --- --------------------- ---

    last = -1e9
    for k in sorted(map(int, manifest.keys())):
        ts = manifest[str(k)]["timestamp"]
        if ts < last:
            if not math.isclose(ts, last, abs_tol=1e-5):
                raise RuntimeError(f"timestamp 非单调: {last} -> {ts}")
        last = ts

    out_json = os.path.join(OUTPUT_DIR, OUTPUT_JSON_NAME)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Written: {out_json}")
    print(f"Frames: {len(manifest)}")
    print(f"Input Frames (with RGB): {min(NUM_INPUT_FRAMES, len(manifest))}")
    print("相机：", SENSOR_CHANNELS)

if __name__ == "__main__":
    main()