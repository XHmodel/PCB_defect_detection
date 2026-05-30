# 训练模型2.0
# ==================== 1. 导入库（放在外面，这是安全的）====================
import os
import torch
import timm
from anomalib.data import Folder
from anomalib.models import Patchcore
from anomalib.engine import Engine

# ==================== 2. 训练入口（所有操作都放在保护罩里）====================
if __name__ == '__main__':
    # 设置多进程启动方式，适配Windows系统
    torch.multiprocessing.freeze_support()

    # 路径配置
    LOCAL_MODEL_DIR = r"E:\PythonProject\PCB_defect detecting\wide_resnet50_2.racm_in1k"
    TRAIN_DIR = r"E:\PythonProject\PCB_defect detecting\data_generation\sliced_dataset\train"

    # 加载backbone
    print("🧠 从本地加载 wide_resnet50_2 模型...")
    backbone = timm.create_model(
        "wide_resnet50_2",
        pretrained=False,
        pretrained_cfg_overlay=dict(file=os.path.join(LOCAL_MODEL_DIR, "model.safetensors")),
    )
    print("✅ Backbone 加载完成！")

    # 加载数据
    print("📂 加载数据集...")
    datamodule = Folder(
        name="pcb",
        root=TRAIN_DIR,
        normal_dir="good_plus",
        abnormal_dir="good_plus",
    )

    # 创建模型
    print("🧠 初始化 Patchcore 模型...")
    model = Patchcore(
        backbone=backbone,
        coreset_sampling_ratio=0.1,
    )

    # 配置引擎
    print("🚀 配置训练引擎...")
    engine = Engine(
        max_epochs=1,
        accelerator="auto",
        devices=1,
        default_root_dir="./results/pcb_patchcore_plus",
    )

    # 开始训练
    print("🚀 开始训练...")
    engine.fit(model=model, datamodule=datamodule)

    print("\n✅ 训练完成！模型权重已保存至 ./results/pcb_patchcore_plus/weights/")