#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境检查脚本 - 运行主脚本前先运行此脚本确保环境正确
"""

import os
import sys

def check_item(name, condition, error_msg=""):
    """检查单个项目"""
    status = "✓" if condition else "✗"
    print(f"  [{status}] {name}")
    if not condition and error_msg:
        print(f"      {error_msg}")
    return condition

def main():
    print("="*60)
    print("Environment Check for Qwen Caption Generation")
    print("="*60)

    all_ok = True

    # 1. 检查 Python 包
    print("\n1. Python Packages:")
    try:
        import torch
        all_ok &= check_item(
            f"PyTorch (version: {torch.__version__})",
            True
        )
        all_ok &= check_item(
            f"CUDA available: {torch.cuda.is_available()}",
            torch.cuda.is_available(),
            "GPU 不可用，推理速度会很慢"
        )
        if torch.cuda.is_available():
            print(f"      GPU: {torch.cuda.get_device_name(0)}")
            print(f"      CUDA version: {torch.version.cuda}")
    except ImportError:
        all_ok &= check_item("PyTorch", False, "请安装: pip install torch")

    try:
        import transformers
        all_ok &= check_item(f"Transformers (version: {transformers.__version__})", True)
    except ImportError:
        all_ok &= check_item("Transformers", False, "请安装: pip install transformers")

    try:
        from nuscenes.nuscenes import NuScenes
        all_ok &= check_item("NuScenes SDK", True)
    except ImportError:
        all_ok &= check_item("NuScenes SDK", False, "请安装: pip install nuscenes-devkit")

    try:
        from qwen_vl_utils import process_vision_info
        all_ok &= check_item("qwen_vl_utils", True)
    except ImportError:
        all_ok &= check_item("qwen_vl_utils", False, "请安装: pip install qwen-vl-utils")

    # 2. 检查文件路径
    print("\n2. File Paths:")

    NUSCENES_ROOT = "/root/autodl-fs/nuscenes_tage"
    MODEL_PATH = "/root/autodl-fs/models/qwen2_5-vl-7b-instruct"
    SPLIT_JSON = os.path.join(NUSCENES_ROOT, "v1.0-mini", "split.json")
    SAMPLES_ZIP = os.path.join(NUSCENES_ROOT, "samples.zip")

    all_ok &= check_item(
        f"nuScenes root: {NUSCENES_ROOT}",
        os.path.isdir(NUSCENES_ROOT),
        f"目录不存在: {NUSCENES_ROOT}"
    )

    all_ok &= check_item(
        f"Qwen model: {MODEL_PATH}",
        os.path.isdir(MODEL_PATH),
        f"模型目录不存在: {MODEL_PATH}"
    )

    check_item(
        f"split.json: {SPLIT_JSON}",
        os.path.isfile(SPLIT_JSON),
        "split.json 不存在，将使用所有场景"
    )

    check_item(
        f"samples.zip: {SAMPLES_ZIP}",
        os.path.isfile(SAMPLES_ZIP),
        "samples.zip 不存在，将从文件系统读取图片"
    )

    # 3. 检查输出目录
    print("\n3. Output Directory:")
    OUTPUT_DIR = "../02_caption_template/generated_captions"
    output_abs = os.path.abspath(OUTPUT_DIR)

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"  [✓] Created: {output_abs}")
    else:
        print(f"  [✓] Exists: {output_abs}")

    # 4. 检查 GPU 显存
    print("\n4. GPU Memory:")
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"  [✓] GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"      Total memory: {total:.1f} GB")
                if total < 16:
                    print(f"      [!] 警告: 显存 < 16GB，可能会 OOM")
        else:
            print("  [✗] No GPU available")
    except:
        print("  [?] Cannot check GPU memory")

    # 5. 测试模型加载（可选）
    print("\n5. Model Loading Test (optional):")
    print("  [ ] Skipped - run script to test model loading")
    print("      (模型加载测试已跳过，运行主脚本时会自动测试)")

    # 总结
    print("\n" + "="*60)
    if all_ok:
        print("✓ All critical checks passed!")
        print("You can run: python3 qwen_generate_full.py")
    else:
        print("✗ Some critical checks failed!")
        print("Please fix the issues above before running the script.")
    print("="*60)

    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
