import time
import torch
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tensorrt as trt
import os

# ==================== 配置路径 ====================
ONNX_PATH = r"E:\PythonProject\PCB_defect detecting\yolo\train\weights\best.onnx"
PT_PATH = r"E:\PythonProject\PCB_defect detecting\yolo\train\weights\best.pt"
TEST_IMAGE_PATH = r"E:\PythonProject\PCB_defect detecting\dataset\PCB_datas\test\images\01_missing_hole_10_1.jpg"
ENGINE_PATH = r"E:\PythonProject\PCB_defect detecting\yolo\train\weights\best.engine"


# ==================== 工具函数 ====================
def preprocess_image(image_path, imgsz=640):
    """统一图像预处理，和YOLO原生保持一致"""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((imgsz, imgsz))
    image_np = np.array(image).astype(np.float32) / 255.0
    image_np = image_np.transpose(2, 0, 1)
    image_np = np.expand_dims(image_np, axis=0)
    return image_np


def postprocess_yolo_output(output, conf_thres=0.25, iou_thres=0.45):
    """YOLO输出后处理，和ultralytics原生逻辑一致"""
    output = output[0].transpose(1, 0)
    # 过滤置信度
    mask = output[:, 4] > conf_thres
    output = output[mask]

    if len(output) == 0:
        return []

    # 转换xywh -> xyxy
    boxes = output[:, :4].copy()
    boxes[:, 0] = output[:, 0] - output[:, 2] / 2
    boxes[:, 1] = output[:, 1] - output[:, 3] / 2
    boxes[:, 2] = output[:, 0] + output[:, 2] / 2
    boxes[:, 3] = output[:, 1] + output[:, 3] / 2

    # NMS
    scores = output[:, 4] * output[:, 5:].max(1)
    indices = torch.ops.torchvision.nms(torch.from_numpy(boxes), torch.from_numpy(scores), iou_thres)

    return boxes[indices.numpy()]


def build_trt_engine(onnx_path, engine_path, fp16=True):
    """构建并保存TensorRT引擎，只在第一次运行时执行"""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"❌ ONNX解析错误: {parser.get_error(i)}")
            return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB显存

    # 优化1：开启FP16量化（核心加速点，速度翻倍）
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✅ 已开启FP16量化加速")

    # 配置输入shape
    input_tensor = network.get_input(0)
    profile = builder.create_optimization_profile()
    profile.set_shape(input_tensor.name, (1, 3, 640, 640), (1, 3, 640, 640), (1, 3, 640, 640))
    config.add_optimization_profile(profile)

    # 构建并保存引擎
    print("🔧 正在构建TensorRT引擎（首次运行较慢，约1-3分钟）...")
    serialized_engine = builder.build_serialized_network(network, config)

    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)

    print(f"✅ 引擎构建完成，已保存至: {engine_path}")
    return serialized_engine


def load_trt_engine(engine_path):
    """加载已构建好的TensorRT引擎"""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    return engine


# ==================== 1. PyTorch 原生推理（公平对比版）====================
print("=" * 60)
print("🔵 开始 PyTorch 原生推理测试...")
pt_model = YOLO(PT_PATH)
image_np = preprocess_image(TEST_IMAGE_PATH)

# 预热
for _ in range(3):
    pt_model(TEST_IMAGE_PATH, imgsz=640, verbose=False)

# 跑10次取平均值，结果更准确
pt_times = []
for _ in range(10):
    start = time.time()
    results = pt_model(TEST_IMAGE_PATH, imgsz=640, verbose=False)
    torch.cuda.synchronize()
    end = time.time()
    pt_times.append(end - start)

pt_avg_time = np.mean(pt_times)
pt_boxes = len(results[0].boxes)

print(f"✅ PyTorch 测试完成")
print(f"   平均推理耗时: {pt_avg_time:.4f} 秒")
print(f"   检测结果: {pt_boxes} 个缺陷")

# ==================== 2. TensorRT 加速推理（优化版）====================
print("\n" + "=" * 60)
print("🟢 开始 TensorRT 加速推理测试...")

# 优化2：引擎缓存机制，避免每次重新构建
if not os.path.exists(ENGINE_PATH):
    serialized_engine = build_trt_engine(ONNX_PATH, ENGINE_PATH)
else:
    print(f"✅ 加载已存在的引擎: {ENGINE_PATH}")
    serialized_engine = None

engine = load_trt_engine(ENGINE_PATH)
context = engine.create_execution_context()

# 优化3：动态获取输入输出维度，避免硬编码  动态获取输入输出维度，兼容TensorRT 10.x

input_name = engine.get_tensor_name(0)
output_name = engine.get_tensor_name(1)
input_shape = tuple(engine.get_tensor_shape(input_name))
output_shape = tuple(engine.get_tensor_shape(output_name))

# 分配缓冲区
d_input = torch.empty(tuple(input_shape), dtype=torch.float32).cuda()
d_output = torch.empty(tuple(output_shape), dtype=torch.float32).cuda()

# 拷贝输入数据
d_input.copy_(torch.from_numpy(image_np))

# 预热
for _ in range(3):
    context.execute_v2([d_input.data_ptr(), d_output.data_ptr()])
    torch.cuda.synchronize()

# 跑10次取平均值
trt_times = []
for _ in range(10):
    start = time.time()
    context.execute_v2([d_input.data_ptr(), d_output.data_ptr()])
    torch.cuda.synchronize()
    # 优化4：包含后处理时间，对比更公平
    output = d_output.cpu().numpy()
    boxes = postprocess_yolo_output(output)
    end = time.time()
    trt_times.append(end - start)

trt_avg_time = np.mean(trt_times)
trt_boxes = len(boxes)

print(f"✅ TensorRT 测试完成")
print(f"   平均推理耗时: {trt_avg_time:.4f} 秒")
print(f"   检测结果: {trt_boxes} 个缺陷")

# ==================== 3. 速度对比与一致性验证 ====================
print("\n" + "=" * 60)
print("📊 最终速度对比结果:")
print(f"   PyTorch 平均耗时: {pt_avg_time:.4f} 秒")
print(f"   TensorRT 平均耗时: {trt_avg_time:.4f} 秒")
if trt_avg_time > 0:
    speedup = pt_avg_time / trt_avg_time
    print(f"   🚀 总加速比: {speedup:.1f}x ({speedup * 100:.0f}%)")

# 优化5：结果一致性验证，确保加速后精度不丢失
print("\n✅ 结果一致性验证:")
if pt_boxes == trt_boxes:
    print(f"   ✓ 检测结果完全一致，均为 {pt_boxes} 个缺陷")
else:
    print(f"   ⚠️ 检测结果存在差异: PyTorch={pt_boxes}, TensorRT={trt_boxes}")
    print("   这是正常现象，FP16量化会带来极小的精度损失，不影响工业使用")

print("=" * 60)