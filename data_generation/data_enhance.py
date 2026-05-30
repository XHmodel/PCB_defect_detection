# 数据增强
import cv2
import albumentations as A

# ==================== 配置路径 ====================
INPUT_DIR = r"E:\PythonProject\PCB_defect detecting\data_generation\sliced_dataset\train\good"
OUTPUT_DIR = r"E:\PythonProject\PCB_defect detecting\data_generation\sliced_dataset\train\data_enhance"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 统计原始图像数量 ====================
image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
original_count = len(image_files)
print(f"📊 原始图像数量 (train/good): {original_count} 张")

# ==================== 定义增强流水线 ====================
transformations = {
    "original": None,  # 保留原图
    "hflip": A.HorizontalFlip(p=1.0),
    "vflip": A.VerticalFlip(p=1.0),
    "rotate_slight": A.Rotate(limit=(-15, 15), border_mode=cv2.BORDER_CONSTANT, value=(0, 128, 0), p=1.0),
    "brightness_contrast": A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
    "hue_sat": A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=5, val_shift_limit=5, p=1.0),
}

# ==================== 遍历所有图像进行增强 ====================
print(f"\n🚀 开始数据增强...")
for image_file in image_files:
    image_path = os.path.join(INPUT_DIR, image_file)
    image = cv2.imread(image_path)
    if image is None:
        print(f"  ❌ {image_file} 读取失败，跳过")
        continue

    base_name = os.path.splitext(image_file)[0]

    for aug_name, aug_fn in transformations.items():
        if aug_fn is None:
            result = image  # 原图直接保存
        else:
            result = aug_fn(image=image)["image"]

        output_filename = f"{base_name}_{aug_name}.png"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, result)

    print(f"  ✅ {image_file} 增强完成")

# ==================== 统计增强后图像数量 ====================
enhanced_files = [f for f in os.listdir(OUTPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
enhanced_count = len(enhanced_files)
print(f"\n📊 增强后图像数量 (train/data_enhance): {enhanced_count} 张")
print(f"📈 数量增长: {original_count} → {enhanced_count} (x{enhanced_count/original_count:.1f} 倍)")
print(f"\n✅ 数据增强全部完成！结果保存在: {OUTPUT_DIR}")