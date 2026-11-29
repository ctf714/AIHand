# AIHand v2.0 重构架构设计方案

> **目标**：从零重建一个**架构清晰、算法可靠、前后端完备、开箱即用**的 AI 智能手相分析系统，彻底解决 v1 原型在泛化能力、模型体积、数据对齐、主线分类与工程管理上的瓶颈。

---

## 一、v1 痛点复盘与核心破局点

结合本地代码、数据集与硬件环境（**NVIDIA RTX 4060 Laptop 8GB**、Python 3.12 + PyTorch 2.5 CUDA、Node.js 24、本地已有 **1,039 张 PLSU** 数据集）的实测分析，v1 的核心瓶颈及 v2 的对应重构策略如下：

| 维度 | v1 实测问题 | v2 核心破局方案 |
| :--- | :--- | :--- |
| **手掌检测与预处理** | 使用 Otsu 阈值检测手掌，只适配白底 PLSU 图；`1600×1200` 整图直接缩放到 `512×512`，而前景掌纹仅占 **0.62%**，导致细线断裂/消失 | 引入 **MediaPipe Hands（21 关键点 + 左右手识别）**：在复杂真实背景中精准定位手掌，旋转扶正并裁剪标准正方形 **Palm ROI**，大幅提升前景占比与泛化能力 |
| **分割模型与训练** | `ResNetUNet` 在 2048 通道堆叠 CFM+ASPP，单权重高达 **~907 MB**；多分类下 `Sigmoid` 与 `CrossEntropyLoss` 冲突；旋转/抖动增强未同步作用于 Mask | 采用轻量编码器-解码器（如 `ResNet34-UNet` 或 `ConvNeXt-Tiny/SegFormer-B0`，权重 **< 90 MB**，导出 ONNX FP16 **< 50 MB**）；用 **Albumentations** 严格同步增强；引入 **BCEWithLogits + Dice + clDice** 专攻细长纹线连通性；开启 AMP 混合精度适配 8GB 显存 |
| **三大主线分类** | PLSU 真值仅含**纯二值**掩码（无三大主线标注）；主流程未实现线种分类，仅统一画蓝线 | **两步走 + DeepSeek 主线分类接口**：先在标准 Palm ROI 上做好高精度二值纹线分割，再通过**骨架拓扑图拆解（分叉/交叉点解耦 + 原子线段提取）**生成结构化候选线段，调用 **DeepSeek API**（密钥通过 `.env` 管理，绝不入库）结合 MediaPipe 21 关键点坐标完成感情线/智慧线/生命线/事业线归类与断线拼接，并保留离线几何兜底分类器 |
| **特征量化与解读** | 无量化指标，无手相解读引擎 | 基于手掌解剖尺度（掌宽/掌高）做无量纲特征提取（长度、曲率、起止分区、断点数、分叉数、清晰度）→ **声明式 YAML 规则引擎**（每条结论可溯源）+ **可选 LLM 润色接口** |
| **应用与前后端** | 仅有一个重复推理 3 次的 Tkinter 窗口，缺少 Web 交互 | **FastAPI 后端 + React/TypeScript/Vite Web 前端**：后端返回矢量折线与结构化特征，前端用 **Canvas** 实现交互式图层叠加与点击联动解读 |
| **工程与 Git 治理** | 根目录堆砌 30+ 调试图，`.gitignore` 误屏蔽 `docs/` 与源码，本地 `master` 与远端孤儿分支 `new-master` 割裂，权重未托管导致 clone 后不可运行 | 规范 **Monorepo 目录结构**，训练与推理共享 `palm_core` 包，归档旧代码、统一 `main` 分支，权重通过 GitHub Releases 托管（不入库） |

---

## 二、系统总体架构

```mermaid
flowchart TB
    subgraph FE["Frontend (apps/web - React + TS + Vite + Tailwind)"]
        UI_Upload["图片上传 / 移动端拍照 / 质量预检"]
        UI_Canvas["Canvas 交互式掌纹标注层 (主线开关/悬停高亮)"]
        UI_Report["结构化手相报告 + 量化指标可视化 + 历史记录"]
    end

    subgraph BE["Backend API (apps/api - FastAPI + Pydantic v2 + SQLite)"]
        API_Route["REST API (/api/v1/analyze, /history, /health)"]
        API_Store["本地文件存储 + SQLite 轻量元数据"]
        API_Service["分析编排服务 (单次推理, 异步/线程池隔离)"]
    end

    subgraph CORE["Core Package (packages/palm_core - Python)"]
        S1["1. 手掌定位与规范化对齐 (MediaPipe 21点)"]
        S2["2. 掌纹分割推理 (ONNX Runtime / PyTorch)"]
        S3["3. 骨架拓扑图与三大主线分类"]
        S4["4. 解剖尺度归一化特征量化"]
        S5["5. 手相解读引擎 (YAML规则库 + 可选LLM润色)"]
    end

    subgraph TRAIN["Offline Training & Eval (packages/palm_core/training)"]
        T1["PLSU -> MediaPipe ROI 预处理"]
        T2["Albumentations 同步增强 + AMP 训练"]
        T3["离线评测 (IoU / F1 / 连通性) & ONNX 导出"]
    end

    UI_Upload -->|Multipart 图片| API_Route
    API_Route --> API_Service
    API_Service --> S1 --> S2 --> S3 --> S4 --> S5
    S5 -->|结构化 JSON + 矢量折线 + 报告| API_Service
    API_Service --> API_Store
    API_Route -->|JSON 响应| UI_Canvas
    API_Route -->|JSON 响应| UI_Report
    T1 --> T2 --> T3 -.导出轻量权重.-> S2
```

---

## 三、核心算法五阶段流水线设计 (`palm_core`)

### Stage 1：手掌检测与规范化对齐（最关键的架构升级）
* **输入**：用户任意拍摄的手掌照片（允许复杂背景、旋转、不同距离、左/右手）。
* **处理**：
  1. **图像质量预检**：亮度、模糊度（Laplacian 方差）、分辨率检查，提前给出友好拍照提示（而非静默输出乱码）。
  2. **MediaPipe Hands 推理**：输出 21 个手掌关键点坐标、置信度以及 `Left` / `Right` 标签。
  3. **规范化坐标系对齐**：以手腕（`0`）到中指根部（`9`）为竖直主轴做仿射旋转扶正；若为左手或右手，统一记录镜像标识以便下游规则共用一套坐标系；以掌心（`0, 5, 9, 13, 17` 凸包中心）为中心按掌宽比例裁切标准 `512×512` **Palm ROI**，同时保存 **仿射逆矩阵 $M^{-1}$**。
* **效果**：让训练数据（PLSU）与真实用户拍照处于**完全一致的几何分布**下，彻底摆脱对纯白背景的依赖。

### Stage 2：轻量化掌纹分割模型
* **任务定位**：优先攻克高精度的**二值掌纹分割**（直接对应 PLSU 1,039 张真实人工标注，避免被低质量规则伪标签污染）。
* **模型选型**：
  * 主推：**`ResNet34-UNet`**（约 24M 参数，FP32 ~95 MB，ONNX FP16 ~48 MB）或 **`ConvNeXt-Tiny / MobileNetV3-UNet`**（可选作为轻量对照），统一通过配置文件切换，**训练与推理严格复用同一定义**。
  * 输出层返回原始 `logits`，避免与损失函数耦合。
* **训练策略（针对 RTX 4060 8GB 优化）**：
  * **数据集划分**：固定随机种子，按 `75% / 15% / 10%` 划分 Train / Val / Test（测试集严格隔离不参与调参）。
  * **同步增强（Albumentations）**：小角度旋转（±15°）、缩放平移、轻微弹性形变、亮度对比度/阴影/色温扰动、高斯噪声与轻微运动模糊（模拟手机手抖）。
  * **复合损失函数**：`BCEWithLogits (pos_weight) + Dice Loss + clDice Loss`（clDice 专门约束细长管状/线状结构的拓扑连通性，显著减少掌纹断裂）。
  * **训练工程**：PyTorch AMP 混合精度、AdamW + Warmup Cosine LR、TensorBoard/CSV 指标追踪，保存最佳模型并一键导出 `.onnx`。

### Stage 3：骨架拓扑图与 DeepSeek 主线分类接口（重点验证与迭代环节）
* **骨架图建模**：对分割概率图做自适应阈值/滞后连接 + 细化抽骨架，并在交叉点/分叉点（度 ≥ 3）处拆解为干净的**原子候选线段（edges）**，记录节点连接关系（图邻接表）与切线方向。
* **DeepSeek 主线分类接口（核心语义归类）**：
  * 将规范化后的 MediaPipe 21 关键点坐标 + 所有候选线段的几何采样点、长度、方向角、曲率、邻接关系（以及标注编号的可视化辅助图，若模型支持视觉输入）封装为结构化输入发送给 **DeepSeek API**（配置通过 `.env` 中的 `DEEPSEEK_API_KEY` 注入，严禁硬编码或提交至 Git）；
  * DeepSeek 输出严格 JSON：每条主线（`heart_line` / `head_line` / `life_line` / 可选 `fate_line`）对应的有序 `segment_ids` 列表、置信度与判定依据，自动处理 Y/X 交叉点、断线拼接与断掌等复杂情形；
  * 内置**离线几何规则分类器作为兜底（Fallback）**，确保无网/API 异常时系统依然可用。
* **即时可视化验证机制**：每轮调整拓扑切割与分类逻辑后，均在 PLSU 测试集与真实自拍手掌图上输出对比图并人工/视觉复核，若拓扑切割出现严重粘连或漏切立即迭代改进，遇到算法上限时第一时间向项目负责人同步。
* **坐标回映**：利用逆矩阵 $M^{-1}$ 将合并平滑后的主线折线点集无损映射回原图坐标系，直接输出给前端 Canvas 绘制。

### Stage 4：无量纲特征量化
所有长度/位置均以**掌宽 $W_{\text{palm}} = \|P_5 - P_{17}\|$** 与 **掌高 $H_{\text{palm}} = \|P_0 - P_9\|$** 归一化，消除拍摄距离影响：
* **基础几何**：相对长度、弯曲度（弧长/弦长比 + 最大弧高比）、走向倾角。
* **解剖位置**：起止点所处掌区（例如感情线止于食指下 / 中指下、生命线与智慧线起点粘连长度）。
* **纹路质量**：清晰度/深浅（沿骨架采样的分割概率均值）、主线断点次数（`breaks`）、显著分叉数（`forks`）。
* **手型补充**：基于关键点计算的掌宽长比、指长掌长比（用于辅助区分手型维度）。

### Stage 5：双层手相解读引擎
1. **核心层 — 声明式 YAML 规则引擎**（默认 100% 离线可用）：
   * 规则文件与代码分离（`packages/palm_core/config/rules/*.yaml`），基于 Stage 4 量化指标触发对应条目；
   * 输出多维度结构化解读（**情感模式、思维与决策、精力与节奏、手型特质、综合摘要**），**每条解读附带触发依据**（例如「感情线相对长度 0.86，延伸至食指下方」），透明且可控。
2. **可选层 — LLM 报告润色适配器**：
   * 预留标准 OpenAI-Compatible 接口，开启后仅将「已提取的量化特征 + 规则命中结果」交由大模型润色为自然流畅的综合报告，禁止模型凭空臆造不存在的纹路特征；并固定附带娱乐性质声明。

---

## 四、项目目录结构（Monorepo）

```text
AIHand/
├── apps/
│   ├── web/                          # 前端：React 19 + TypeScript + Vite + TailwindCSS
│   │   ├── src/
│   │   │   ├── components/           # 上传区、Canvas 交互叠加画布、指标卡片、报告面板
│   │   │   ├── pages/                # 分析主页、历史记录页
│   │   │   ├── services/             # 类型安全的 API 请求封装
│   │   │   └── types/                # 与后端对齐的 TS 数据契约
│   │   └── package.json
│   └── api/                          # 后端：FastAPI + Pydantic v2 + SQLite
│       ├── app/
│       │   ├── api/v1/               # /analyze, /history, /health 路由
│       │   ├── core/                 # 配置管理 (pydantic-settings)、日志、异常处理
│       │   ├── schemas/              # 请求/响应数据契约
│       │   ├── services/             # 推理单例管理、存储与历史记录服务
│       │   └── main.py
│       └── tests/
├── packages/
│   └── palm_core/                    # 核心算法与解读库 (训练与推理共享，editable 安装)
│       ├── config/
│       │   ├── train_default.yaml    # 训练超参配置
│       │   └── rules/                # 手相学规则库 (heart.yaml, head.yaml, life.yaml 等)
│       ├── data/                     # MediaPipe ROI 批量构建、Dataset、Albumentations 增强
│       ├── models/                   # 轻量 UNet 架构、clDice/Dice+BCE 损失、ONNX 导出
│       ├── training/                 # Trainer、评估指标 (IoU/F1/clDice)、命令行入口
│       ├── pipeline/                 # 端到端推理：aligner / segmenter / topology / features
│       └── interpreter/              # YAML 规则引擎 + 可选 LLM 适配器
├── scripts/                          # 一键脚本：数据预处理、训练启动、ONNX 导出、全栈启动
├── tests/                            # palm_core 单元测试与回归评测
├── docs/                             # 架构设计、API 契约、模型实验记录（纳入 Git 追踪）
├── data/                             # [Git忽略] raw/plsu (保留现有1039张图) + processed/roi
├── artifacts/                        # [Git忽略] checkpoints/、onnx/、logs/、legacy/
├── pyproject.toml                    # 统一 Python 包与依赖定义
├── .gitignore                        # 精准忽略规则（不误杀 docs/ 和源码）
└── README.md
```

---

## 五、API 响应契约预览（前后端解耦关键）

`POST /api/v1/analyze` 不只返回一张涂好线的死图，而是返回**结构化矢量数据 + 特征 + 解读**，让前端具备丝滑的交互体验：

```json
{
  "record_id": "20261129_a1b2c3",
  "image_meta": { "width": 1200, "height": 1600, "handedness": "Right", "quality_score": 0.92 },
  "landmarks": [[0.51, 0.88], "... 21 normalized points ..."],
  "lines": {
    "heart_line": {
      "detected": true,
      "points": [[320, 540], [380, 525], "..."],
      "features": { "norm_length": 0.84, "curvature": 1.12, "breaks": 0, "forks": 1, "clarity": 0.88, "end_zone": "under_index" }
    },
    "head_line": { "...": "..." },
    "life_line": { "...": "..." }
  },
  "interpretation": {
    "summary": "...",
    "dimensions": [
      { "key": "emotion", "title": "情感与人际", "line_ref": "heart_line", "text": "...", "evidence": ["相对长度 0.84（较长）", "末端延伸至食指下方"] }
    ],
    "disclaimer": "本分析结果基于图像几何特征与传统手相规则生成，仅供趣味参考。"
  }
}
```

---

## 六、Git 与工作区彻底重建方案

1. **只保留原始数据与运行环境，彻底清理旧工程**：
   * 完整保留 1,039 张原始 PLSU 数据集（迁至 `data/raw/plsu/`）及 1 张真实手掌测试样张（迁至 `data/samples/real_palm_01.jpg`）；
   * 保留可用的 Python 3.12 + PyTorch CUDA 虚拟环境 `.venv/`（清理冗余的 `venv_312/`）；
   * 彻底删除旧版 v1 全部代码、旧权重、调试图、`annotated_output/`、`organized/` 与旧文档，从零重建。
2. **干净的 Git 仓库与密钥安全**：
   * 重建干净的 `main` 分支作为唯一主开发分支；
   * 修正 `.gitignore`（精准忽略 `/data/`、`/artifacts/`、`.env`、虚拟环境等，确保 `docs/` 与源码全部受版本控制）；
   * `DEEPSEEK_API_KEY` 仅保存在本地 `.env`（已被 `.gitignore` 严格忽略），仓库仅提交 `.env.example` 模板；
   * 修复本地 Git 代理/上游配置，完成端到端验收后统一同步至 GitHub 并将默认分支切为 `main`。

---

## 七、分阶段开发路线图

| 阶段 | 核心交付物 | 验收标准 |
| :--- | :--- | :--- |
| **Phase 0：工程初始化** | 归档 v1、搭建 Monorepo 目录、`pyproject.toml`、精准 `.gitignore`、测试框架与 `palm_core` 骨架 | `pytest` 可跑通，目录整洁，PLSU 数据就位 |
| **Phase 1：ROI 数据管线与分割模型** | MediaPipe 批量对齐脚本、同步增强 Dataset、轻量分割模型训练（RTX 4060 AMP）与 ONNX 导出 | 测试集分割指标显著超越 v1，模型体积 `< 100 MB`（ONNX `< 50 MB`），提供真实自拍图可视化对比 |
| **Phase 2：骨架拓扑与主线量化** | 方向感知断点补全、21 关键点引导的三大主线分类、无量纲特征提取 + 离线批量可视化评测 | 在测试集与真实手机拍照图上能稳定标出红/绿/蓝三大主线并输出完整特征 JSON |
| **Phase 3：规则引擎与 FastAPI 后端** | YAML 手相规则库、解读引擎（+可选 LLM 适配）、FastAPI 接口与 SQLite 历史存储 | Swagger `/docs` 可完整测试上传→分析→历史查询，单次推理端到端 `< 500ms` |
| **Phase 4：交互式 Web 前端** | React + TS + Vite 前端：拖拽/拍照上传、Canvas 交互高亮三大主线、特征指标展示、历史记录 | 桌面端与移动端浏览器完整跑通全流程 |
| **Phase 5：体验打磨与仓库发布** | 异常场景提示（无手/过暗/模糊）、端到端测试、一键启动脚本、全新 README 与远端同步 | 完整文档 + 一键拉起服务 + GitHub `main` 分支整洁上线 |
