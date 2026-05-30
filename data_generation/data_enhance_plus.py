# 数据增强plus版
import os
import cv2
import random
import albumentations as A

# ==================== 配置路径 ====================
# 原始切片图路径（刚提取的135张）
INPUT_DIR = r"E:\PythonProject\PCB_defect detecting\data_generation\sliced_dataset\train\img_original"
# 增强后图像输出路径（新文件夹）
OUTPUT_DIR = r"E:\PythonProject\PCB_defect detecting\data_generation\sliced_dataset\train\data_enhance_plus"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 统计原始图像数量 ====================
image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
original_count = len(image_files)
print(f"📊 原始切片图数量: {original_count} 张")

# ==================== 定义增强流水线 ====================
# 1. 基础增强
transform_basic = {
    "original": None,
    "hflip": A.HorizontalFlip(p=1.0),
    "vflip": A.VerticalFlip(p=1.0),
    "brightness_contrast": A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
    "hue_sat": A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=5, val_shift_limit=5, p=1.0),
}

# 2. 进阶增强：随机裁剪+缩放、平移、小角度旋转
transform_advanced = {
    "resized_crop": A.RandomResizedCrop(size=(256, 256), scale=(0.8, 1.0), ratio=(0.9, 1.1), p=1.0),
    "shift": A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=0, p=1.0),
    "rotate_slight": A.Rotate(limit=(-10, 10), border_mode=cv2.BORDER_CONSTANT, value=(0, 128, 0), p=1.0),
}

# 3. CutMix 和 Mosaic 函数
def apply_cutmix(image1, image2):
    h, w = image1.shape[:2]
    cx = random.randint(0, w - 1)
    cy = random.randint(0, h - 1)
    cut_w = random.randint(w // 4, w // 2)
    cut_h = random.randint(h // 4, h // 2)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)
    paste_region = cv2.resize(image2, (x2 - x1, y2 - y1))
    result = image1.copy()
    result[y1:y2, x1:x2] = paste_region
    return result

def apply_mosaic(images):
    h, w = images[0].shape[:2]
    images = [cv2.resize(img, (w, h)) for img in images]
    top = cv2.hconcat([images[0], images[1]])
    bottom = cv2.hconcat([images[2], images[3]])
    return cv2.vconcat([top, bottom])

# ==================== 遍历所有图像进行增强 ====================
print(f"\n🚀 开始数据增强 Plus...")
all_images = []
for image_file in image_files:
    image_path = os.path.join(INPUT_DIR, image_file)
    image = cv2.imread(image_path)
    if image is not None:
        all_images.append((image_file, image))

for image_file, image in all_images:
    base_name = os.path.splitext(image_file)[0]

    # 基础增强
    for aug_name, aug_fn in transform_basic.items():
        if aug_fn is None:
            result = image
        else:
            result = aug_fn(image=image)["image"]
        output_filename = f"{base_name}_{aug_name}.png"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, result)

    # 进阶增强
    for aug_name, aug_fn in transform_advanced.items():
        result = aug_fn(image=image)["image"]
        output_filename = f"{base_name}_{aug_name}.png"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, result)

    print(f"  ✅ {image_file} 基础+进阶增强完成")

# CutMix 增强
print("\n🧩 进行 CutMix 增强...")
random.shuffle(all_images)
for i in range(0, len(all_images) - 1, 2):
    img1_name, img1 = all_images[i]
    img2_name, img2 = all_images[i + 1]
    cutmix_result = apply_cutmix(img1, img2)
    output_filename = f"cutmix_{img1_name}_{img2_name}.png"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    cv2.imwrite(output_path, cutmix_result)
print("  ✅ CutMix 增强完成")

# Mosaic 增强
print("\n🧩 进行 Mosaic 增强...")
for i in range(0, len(all_images) - 3, 4):
    mosaic_images = [all_images[j][1] for j in range(i, i + 4)]
    mosaic_result = apply_mosaic(mosaic_images)
    img_names = "_".join([all_images[j][0] for j in range(i, i + 4)])
    output_filename = f"mosaic_{img_names}.png"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    cv2.imwrite(output_path, mosaic_result)
print("  ✅ Mosaic 增强完成")

# ==================== 统计增强后图像数量 ====================
enhanced_files = [f for f in os.listdir(OUTPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
enhanced_count = len(enhanced_files)
print(f"\n📊 增强后图像数量 (data_enhance_plus): {enhanced_count} 张")
print(f"📈 数量增长: {original_count} → {enhanced_count} (x{enhanced_count/original_count:.1f} 倍)")
print(f"\n✅ 数据增强 Plus 全部完成！结果保存在: {OUTPUT_DIR}")