# 基于图神经网络的图像裂缝检测 (GAT-Hybrid)

本项目基于 PyTorch Geometric 实现 Patch 级别的图像裂缝检测，支持 GCN/GAT 以及混合 CNN 特征版本（Hybrid），并提供训练、推理和 Web 界面展示。

## 目录

1. [环境安装](#1-环境安装)
2. [数据准备](#2-数据准备)
3. [项目结构](#3-项目结构)
4. [模型训练](#4-模型训练)
5. [模型推理](#5-模型推理)
6. [Web 界面](#6-web-界面)

---

## 1. 环境安装

建议使用 Python 3.10+，并安装 [PyTorch](https://pytorch.org/)（需与 CUDA 版本匹配）。

```bash
# 进入项目根目录
cd project
# 安装依赖
pip install -r requirements.txt
```

---

## 2. 数据准备

### 2.1 目录结构

将所有**成对**的图片与 LabelMe 标注文件放在同一目录下（例如 `data/`）：

- `xxx.jpg`（或 `.png` 等格式）
- `xxx.json`（**必须与图片同名**）

脚本会自动忽略没有对应 JSON 标注的图片。

### 2.2 标注规范

- LabelMe 标注的裂缝类型标签（`label`）请使用整数：`1`（横向）、`2`（纵向）、`3`（斜向）、`4`（网状）。
- 训练任务为**裂缝/背景二分类**，整图类型仅用于评估分层统计。

---

## 3. 项目结构

```
project/
├── README.md
├── requirements.txt
├── data/                     # 存放原始图片 + LabelMe JSON
├── cache/                    # 图结构缓存（自动生成）
├── runs/                     # 训练输出（每次运行生成一个时间戳目录）
│   └── YYYYMMDD-HHMMSS/
│       ├── args.json
│       ├── model.pt          # 最优模型权重
│       └── vis/              # 验证集可视化
├── runs_cls/                 # 裂缝类型分类模型输出
├── src/                      # 核心代码
│   ├── train.py              # 裂缝检测训练
│   ├── infer.py              # 裂缝检测推理
│   ├── train_cls.py          # 裂缝类型分类训练
│   ├── infer_cls.py          # 裂缝类型分类推理
│   ├── predict_det_cls.py    # 检测 + 分类联合推理
│   └── ...
└── web_ui/                   #web界面
    ├── static    
    │   └── style.css
    ├── templates
    │   └── index.html
    ├── app.py                #启动脚本
    └── infer_runner.py
``` 

---

## 4. 模型训练

### 4.1 裂缝检测模型训练

```powershell
python -m src.train --data_dir ".\data" 
  --model gat_hybrid_res 
  --epochs 400 
  --batch_size 2 
  --grad_accum 4 
  --lr 3e-4 
  --optimizer adamw 
  --weight_decay 0.01 
  --scheduler cosine 
  --min_lr 1e-6 
  --hidden 128 
  --patch 16 
  --patch_ds 8 
  --connectivity 8 
  --crack_ratio_threshold 0.03 
  --loss bce 
  --no-soft_labels 
  --no-auto_pos_weight 
  --pos_weight 14 
  --amp 
  --sweep_thresholds 
  --early_stop 
  --patience 50 
  --min_delta 1e-4 
  --monitor f1
```

训练完成后，最优模型会保存在 `runs/时间戳/model.pt`。

### 4.2 裂缝类型分类模型训练（可选）

首先从 LabelMe 标注构建分类数据集：这里直接继承自检测数据集data
```powershell
python -m src.build_cls_dataset 
  --data_dir ".\data" 
  --out_dir ".\cls_data" 
  --mode image 
  --val_ratio 0.2 
  --seed 42 
  --min_area 200
```

然后训练分类模型：

```powershell
python -m src.train_cls 
  --cls_data_dir ".\cls_data" 
  --arch mobilenet_v3_small 
  --image_size 224 --epochs 50 
  --batch_size 16 --lr 3e-4 
  --early_stop --patience 8 
  --monitor macro_f1 
  --vis_every 1 
  --vis_num 16
```

---

## 5. 模型推理

### 5.1 裂缝检测（单张图片）

```powershell
python -m src.infer 
  --weights ".\runs\你的模型权重\model.pt" 
  --image ".\input\image.jpg" 
  --out ".\output\mask.png" 
  --overlay_out ".\output\overlay.jpg" 
  --threshold 0.95 
  --connectivity 8
```

### 5.2 裂缝检测（批量处理文件夹）

```powershell
python -m src.infer 
  --weights ".\runs\你的模型权重\model.pt" 
  --input_dir ".\input" 
  --out_dir ".\output" 
  --save_overlay 
  --threshold 0.95 
  --connectivity 8
```

### 5.3 检测 + 分类联合推理（单张）

```powershell
python -m src.predict_det_cls 
  --image ".\input\image.jpg" 
  --out_dir ".\output" 
  --det_weights ".\runs\你的模型权重\model.pt" 
  --cls_weights ".\runs_cls\你的模型权重\model_cls.pt" 
  --threshold 0.95 
  --connectivity 8
```

### 5.4 检测 + 分类联合推理（文件夹）

```powershell
python -m src.predict_det_cls `
  --input_dir ".\input" `
  --out_dir ".\output" `
  --det_weights ".\runs\你的模型权重\model.pt" `
  --cls_weights ".\runs_cls\你的模型权重\model_cls.pt" `
  --threshold 0.95 `
  --connectivity 8
```

---

## 6. Web 界面

项目基于 Flask 的本地 Web 界面，方便可视化展示。

```powershell
python web_ui\app.py
```

浏览器打开 `http://127.0.0.1:5050/` 即可使用。支持：
- 选择「仅检测」或「检测+分类」模式
- 上传单张图片或批量文件夹
- 下拉选择已训练的检测/分类权重
- 实时查看推理结果及评估指标图表

---
