垃圾类 垃圾目标检测数据集。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/37ba83f17e1940bc9983284b1e857e24.png)
数据集已经标注好，txt标注，YOLO格式，适用于训练YOLO系列目标检测模型（YOLO5 YOLO8 YOLO9 YOLO10等）数据集已经划分好训练集（4526张图）验证集（1046张图片）测试集（161张图片），包含类别标签文件，数据集标签分为一类:垃圾 。包含类别标签说明文件，数据集标注准确，实测yolo8s map50为94.7%
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/85d4c2cd77fc451abf722174ea568b7c.png)


**垃圾目标检测数据集**。基于你提供的数据划分（训练/验证/测试）和实测精度（mAP50 94.7%），这非常适合用于**智慧城市、环保监控、自动驾驶清洁车**等项目的模型训练。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9302ddd1a4754783b27bc833c613ed67.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/128c6e7df3974db6965f7b240d03a8f3.png)

### 📊 1. 垃圾目标检测数据集概况

| 项目属性 | 详细说明 |
| :--- | :--- |
| **数据集名称** | Garbage-Detection-YOLO (单类别) |
| **目标类别** | **1 类**：`garbage` (垃圾) |
| **标注格式** | **YOLO 格式** (`.txt`: `class_id x_center y_center w h`) |
| **数据总量** | **5,733** 张图像 |
| **数据划分** | **训练集 (Train)**: 4,526 张 (约 79%)**验证集 (Val)**: 1,046 张 (约 18%)**测试集 (Test)**: 161 张 (约 3%) |
| **适用模型** | YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLOv11 等全系列 |
| **实测精度** | **mAP50: 94.7%** (基于 YOLOv8s 模型实测) |
| **数据特点** | 标注准确、场景多样、已预划分、开箱即用 |
| **应用场景** | 街道清洁监控、智能垃圾桶、环卫车自动作业、社区环境治理 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f30ea0d9a1e44d7aa24ac35c84fb0aa2.png)

### 💻 2. YOLOv8 训练代码 (Python)

此代码针对**单类别垃圾检测**进行了优化，复现了高 mAP 的关键配置（如输入分辨率、增强策略）。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/07261fef01d74f028a16248ccb482ac3.png)


#### 📁 前置准备
请确保目录结构如下：
```text
Garbage_Dataset/
├── images/
│   ├── train/  (4526 张)
│   ├── val/    (1046 张)
│   └── test/   (161 张)
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── garbage.yaml  (配置文件，见下方代码块)
```

#### 📄 配置文件 (`garbage.yaml`)
```yaml
path: ./Garbage_Dataset  # 数据集根目录
train: images/train
val: images/val
test: images/test

# 类别数量
nc: 1

# 类别名称
names:
  0: garbage
```

#### 🐍 训练脚本 (`train_garbage.py`)

```python
from ultralytics import YOLO
import torch
import os

def train_garbage_detector():
    print("🚀 开始训练垃圾目标检测模型 (YOLOv8)...")
    
    # 1. 加载模型
    # 推荐使用 yolov8s.pt (平衡速度与精度)，若需更高精度可换 yolov8m.pt
    model = YOLO('yolov8s.pt') 

    # 2. 定义训练参数
    # 关键策略：高分辨率输入 + 强增强 + 单类优化
    results = model.train(
        data='garbage.yaml',          # 数据集配置文件
        epochs=100,                   # 训练轮次 (5000+数据量通常50-100轮收敛)
        imgsz=640,                    # 输入分辨率 (垃圾大小不一，640通常足够，若小垃圾多可调至800)
        batch=16,                     # 批次大小 (根据显存调整，24G显存可设32)
        device='0' if torch.cuda.is_available() else 'cpu',
        workers=8,                    # 数据加载线程数
        
        # --- 优化器设置 ---
        optimizer='SGD',              # SGD 在目标检测中泛化性更好
        lr0=0.01,                     # 初始学习率
        lrf=0.05,                     # 最终学习率
        momentum=0.937,
        weight_decay=0.0005,
        
        # --- 数据增强 (针对垃圾场景) ---
        augment=True,
        hsv_h=0.015,                  # 色调微调 (垃圾颜色多样，但不过度扭曲)
        hsv_s=0.7,                    # 饱和度增强 (区分鲜艳包装纸和暗淡污垢)
        hsv_v=0.4,                    # 亮度增强 (模拟夜间或阴影下的垃圾)
        degrees=0.0,                  # 旋转 (地面垃圾通常不需要大角度旋转，保持水平视角)
        translate=0.1,                # 平移
        scale=0.5,                    # 缩放 (模拟远近不同的垃圾)
        shear=0.0,
        perspective=0.0,
        flipud=0.0,                   # 【重要】禁止上下翻转 (垃圾不会在天上)
        fliplr=0.5,                   # 允许左右翻转
        mosaic=1.0,                   # Mosaic (核心增强，模拟密集垃圾堆场景)
        mixup=0.05,                   # 轻微 Mixup
        
        # --- 训练策略 ---
        patience=20,                  # 早停机制
        save=True,
        save_period=-1,               # 每轮保存
        verbose=True,
        project='runs/garbage_detect',
        name='garbage_yolov8s_v1',
        exist_ok=False,
        seed=42,
        deterministic=True,
        single_cls=True,              # 【关键】强制单类模式，提升收敛速度和精度
        rect=False                    # 关闭矩形训练，增加鲁棒性
    )
    
    print(f"✅ 训练完成！最佳模型保存在: {results.save_dir}/weights/best.pt")
    
    # 3. 在测试集上验证精度 (复现 94.7% mAP)
    print("📊 正在测试集上进行最终验证...")
    metrics = model.val(split='test') # 指定在 test 集上验证
    
    print("-" * 30)
    print(f"🏆 测试结果 (mAP50): {metrics.box.map50:.4f}")
    print(f"🎯 测试结果 (mAP50-95): {metrics.box.map:.4f}")
    print("-" * 30)
    
    # 4. 导出模型 (可选)
    # model.export(format='onnx', simplify=True)
    # print("💾 模型已导出为 ONNX")

if __name__ == '__main__':
    if not os.path.exists('garbage.yaml'):
        print("❌ 错误：未找到 garbage.yaml，请先创建配置文件！")
    else:
        train_garbage_detector()
```

### 💡 3. 项目落地建议

鉴于该数据集实测精度高达 **94.7%**，在实际落地应用中注意以下几点：

1.  **小目标优化**：
    *   如果实际场景中有很多**远处的细小垃圾**（如烟头、纸屑），建议将代码中的 `imgsz` 从 `640` 提升至 `800` 或 `1024`，并适当减小 `batch` size 以适应显存。
2.  **密集遮挡处理**：
    *   垃圾堆往往互相遮挡。代码中开启了 `mosaic=1.0`，这是提升密集检测能力的关键，**不要关闭**。
3.  **部署去重**：
    *   在视频流检测中，同一个垃圾可能会被连续多帧检测到。建议使用 **DeepSORT** 或简单的 **IOU 跟踪** 算法，对同一位置的垃圾进行 ID 锁定，避免重复报警。
4.  **负样本挖掘**：
    *   如果出现误报（例如把地上的树叶、阴影当成垃圾），收集这些误报图片加入训练集，但**不标注**（或标注为背景），重新训练可显著降低误报率。


