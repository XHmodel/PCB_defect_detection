from ultralytics import YOLO
import torch

if __name__ == '__main__':
    # 1. 加载预训练模型（用v8n足够，PCB缺陷检测不需要更大的模型）
    model = YOLO('yolov8n.pt')

    # 2. 8G显存专属优化训练参数
    results = model.train(
        data='dataset.yaml',
        epochs=100,
        imgsz=640,  # 保持640，PCB小缺陷不能再降分辨率
        batch=6,    # 8G显存极限稳定值，比8更稳妥，留1G给系统和后台
        device=0,
        workers=0,  # Windows必须0
        patience=20,
        save=True,
        project='results/pcb_yolo',
        name='train',
        exist_ok=True,

        # --------------------------
        # 核心显存优化参数（必开）
        # --------------------------
        amp=True,  # 自动混合精度训练，8G显存的救命稻草，省30-40%显存
        cache='disk',  # 用磁盘缓存数据集，不用内存，省2-3G内存
        compile=False,  # 关闭torch.compile，会额外占用1-2G显存
        half=True,     # 强制半精度，进一步省显存，40系显卡完全支持

        # --------------------------
        # PCB缺陷检测专属优化
        # --------------------------
        optimizer='AdamW',
        lr0=0.001,
        cos_lr=True,
        close_mosaic=15,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=0,
        perspective=0,
        flipud=0,
        fliplr=0.5
    )