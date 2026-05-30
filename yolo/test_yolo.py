from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载我们训练好的最优模型
    model = YOLO(r'E:\PythonProject\PCB_defect detecting\yolo\train\weights\best.pt')

    # 2. 在测试集上运行验证
    results = model.val(data='dataset.yaml', split='test', batch=8, workers=0)