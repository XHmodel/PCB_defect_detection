# 验证模型效果是否误检
import os
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import Folder

if __name__ == '__main__':
    torch.multiprocessing.freeze_support()

    # ==================== 路径配置 ====================
    TEST_DIR = r"E:\PythonProject\PCB_defect detecting\data_generation\PCB_USED"
    MODEL_PATH = r"E:\PythonProject\PCB_defect detecting\data_generation\results\pcb_patchcore_plus\Patchcore\pcb\latest\weights\lightning\model.ckpt"

    # ==================== 加载模型 ====================
    print("🧠 加载训练好的模型...")
    model = Patchcore.load_from_checkpoint(MODEL_PATH, weights_only=False)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"✅ 模型已加载到 {device}")

    # ==================== 加载验证数据 ====================
    print("📂 加载验证集...")
    datamodule = Folder(
        name="pcb",
        root=TEST_DIR,
        normal_dir=".",
        abnormal_dir=".",  # 测试集只有好板
    )
    datamodule.setup()

    # ==================== 逐张验证 ====================
    print("\n🔍 开始验证...")
    print("=" * 60)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    good_dir = Path(TEST_DIR) / "."
    image_files = [f for f in os.listdir(good_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    total = len(image_files)
    correct = 0

    for image_file in image_files:
        image_path = good_dir / image_file
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)

        # 判断是否为异常（误检）
        anomaly_maps = output[0]  # 取出异常热力图
        pred_score = anomaly_maps.max().item()  # 用热力图中的最大值作为异常分数
        is_anomaly = pred_score > 0.5
        pred_label = "❌ 误检为缺陷" if is_anomaly else "✅ 正确判定为正常"
        if not is_anomaly:
            correct += 1

        print(f"  {image_file}: 异常分数 = {pred_score:.4f} → {pred_label}")

    # ==================== 统计结果 ====================
    accuracy = correct / total * 100
    print("\n" + "=" * 60)
    print(f"📊 验证完成！")
    print(f"  验证集总数: {total} 张")
    print(f"  正确判定为正常: {correct} 张")
    print(f"  误检为缺陷: {total - correct} 张")
    print(f"  准确率: {accuracy:.1f}%")
    print(f"\n💡 解读：准确率越高，说明模型对好板的泛化能力越强，误检率越低。")