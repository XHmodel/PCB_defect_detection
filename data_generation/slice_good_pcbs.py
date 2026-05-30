# 划分10张好板子，切分8张作为训练集，2张为测试集
import os
import cv2
import numpy as np
from pathlib import Path
import random

# ================= 配置区域 =================
CURRENT_DIR = Path(__file__).parent.resolve()
INPUT_DIR = CURRENT_DIR / "PCB_USED"
OUTPUT_DIR = CURRENT_DIR / "sliced_dataset"

PATCH_SIZE = 512
VAL_RATIO = 0.2  # 20% 用作验证
RANDOM_SEED = 42


def slice_image(image_path, output_subdir):
    try:
        # 兼容中文路径读取
        stream = open(str(image_path), "rb").read()
        stream = np.frombuffer(stream, dtype=np.uint8)
        img = cv2.imdecode(stream, cv2.IMREAD_COLOR)

        if img is None:
            print(f"❌ 无法解码图片: {image_path.name}")
            return 0
    except Exception as e:
        print(f"❌ 读取失败: {image_path.name} - {e}")
        return 0

    h, w, _ = img.shape
    count = 0

    # 只要图够大，就切
    # 如果图比 512 小，这里会自动跳过（或者你可以改成 resize）
    if h < PATCH_SIZE or w < PATCH_SIZE:
        print(f"⚠️ 图片太小 ({w}x{h})，跳过: {image_path.name}")
        return 0

    for y in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
        for x in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
            patch = img[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            save_path = output_subdir / f"{image_path.stem}_patch_{y}_{x}.jpg"
            cv2.imwrite(str(save_path), patch)
            count += 1
    return count


def main():
    if not INPUT_DIR.exists():
        print(f"❌ 错误：找不到输入文件夹 {INPUT_DIR}")
        return

    # 1. 定义支持的图片后缀（大小写都包括）
    valid_extensions = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
    all_images = []

    # 2. 收集所有文件
    for ext in valid_extensions:
        all_images.extend(INPUT_DIR.glob(ext))  # 用 glob 只找当前层，不找子目录（除非你需要子目录）

    # 3. 去重（防止同名文件被多次匹配）
    all_images = list(set(all_images))

    # 4. 排序（保证每次运行顺序一致）
    all_images.sort()

    print(f"🔍 扫描目录: {INPUT_DIR}")
    print(f"📂 找到的文件列表: {[f.name for f in all_images]}")  # <--- 这里会打印出所有文件名，看看有没有混进怪东西

    if not all_images:
        print("❌ 没找到任何图片！")
        return

    # 5. 划分训练/验证集
    random.seed(RANDOM_SEED)
    random.shuffle(all_images)

    split_point = int(len(all_images) * (1 - VAL_RATIO))
    train_files = all_images[:split_point]
    val_files = all_images[split_point:]

    print(f"-> 训练集: {len(train_files)} 张")
    print(f"-> 验证集: {len(val_files)} 张")

    # 创建输出目录
    train_dir = OUTPUT_DIR / "train" / "good"
    val_dir = OUTPUT_DIR / "test" / "good"
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 清空旧数据（可选，防止累积）
    for f in train_dir.glob("*"): f.unlink()
    for f in val_dir.glob("*"): f.unlink()

    print("开始切片...")
    train_count = sum(slice_image(f, train_dir) for f in train_files)
    val_count = sum(slice_image(f, val_dir) for f in val_files)

    print("-" * 30)
    print("🎉 任务完成！")
    print(f"训练样本数: {train_count}")
    print(f"验证样本数: {val_count}")


if __name__ == "__main__":
    main()