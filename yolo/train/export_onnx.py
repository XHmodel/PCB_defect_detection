from ultralytics import YOLO

# 1. 加载你训练好的模型
model = YOLO(r'E:\PythonProject\PCB_defect detecting\yolo\train\weights\best.pt')

# 2. 导出为 ONNX 格式
model.export(format='onnx', imgsz=640, half=True)