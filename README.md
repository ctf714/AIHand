# AIHand v2 · 智能掌纹拓扑分析与手相解读系统

AIHand v2 是一个从零重构的全栈 AI 掌纹分析与手相解读系统，包含：
- **`packages/palm_core`**：核心计算机视觉算法与解读引擎（MediaPipe 21 关键点规范化对齐 → 轻量 ResNet34-UNet 分割 → 骨架拓扑拆解 → **DeepSeek 多模态主线分类** → 九宫七丘与流年特征量化 → **135 张中西典籍特征向量映射 + 流年预测解读引擎**）；
- **`apps/api`**：基于 FastAPI + Pydantic v2 + SQLite 的异步后端 API 服务，支持选填年龄与性别以锚定流年推演与左右手参看口径；
- **`apps/web`**：基于 React + TypeScript + Vite + TailwindCSS 的响应式交互式前端，支持 Canvas 图层高亮、关键点开关、原图/ROI 切换、流年时间轴预测、优势/短板对照、典籍映射溯源抽屉与历史记录管理。

---

## 系统架构

详细技术方案与设计决策见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

```text
上传手掌照片
  └─▶ Stage 1: 图像质量预检 + MediaPipe 21 关键点检测 + 旋转扶正与左右手镜像规范化 (512×512 Palm ROI)
  └─▶ Stage 2: 轻量 ResNet34-UNet (ONNX Runtime / PyTorch) 输出主掌纹概率图
  └─▶ Stage 3A: 滞后阈值 + 骨架细化 + 交叉点聚类 + 毛刺修剪 → 提取干净候选线段拓扑图
  └─▶ Stage 3B: DeepSeek (视觉编号叠加图 + 拓扑几何 JSON) 主线分类（感情/智慧/生命/事业线）+ 离线几何兜底
  └─▶ Stage 4: 按掌宽/掌高无量纲特征量化（九宫七丘落点、前中后三段清晰度走势、天人明堂间距、人地共起点脱合流年、35/50岁经典流年坐标）
  └─▶ Stage 5: 135 张中西手相典籍结构化断语库（《神相全编》《麻衣神相》《柳庄相法》《相理衡真》《月波洞中记》、Cheiro、Benham）+ 30 维特征向量映射检索（Top-12 精准召回）+ 反巴纳姆流年预测合成（DeepSeek + 离线确定性引擎）
  └─▶ Web Canvas 交互式高亮渲染 + 流年时间轴/优势盲点/典籍溯源抽屉 + 历史记录持久化
```

---

## 目录结构

```text
AIHand/
├── apps/
│   ├── api/                 # FastAPI 后端服务与接口测试
│   └── web/                 # React + TypeScript + Tailwind 前端
├── packages/
│   └── palm_core/           # 核心算法包（训练、推理、拓扑、分类、特征、解读）
│       ├── config/          # 运行时配置、训练配置、canon/ 135 张中西典籍断语库
│       ├── data/            # PLSU MediaPipe ROI 预处理与同步增强 Dataset
│       ├── models/          # 轻量 ResNet34-UNet 与 BCE+Dice+clDice 损失
│       ├── training/        # AMP 训练、测试评测与 ONNX 导出
│       ├── pipeline/        # aligner / segmenter / topology / classifier / features / analyzer
│       └── interpreter/     # 30 维特征向量映射检索器 (retriever) + 典籍预测解读引擎 (engine)
├── scripts/                 # 端到端验证脚本与一键启动脚本
├── tests/                   # palm_core 单元测试
├── docs/                    # 架构文档
├── data/                    # [本地忽略] raw/plsu、processed/plsu_roi、samples
├── artifacts/               # [本地忽略] 模型权重(.pt/.onnx/.task)、上传图与 SQLite
├── .env.example             # 环境变量模板（请复制为 .env 并填入 DEEPSEEK_API_KEY）
└── pyproject.toml
```

---

## 快速开始

### 1. 环境准备
- Python 3.10+（推荐 3.12 + CUDA GPU）
- Node.js 20+

```bash
# 1) 创建/激活虚拟环境并安装核心包
pip install -e ".[dev]"

# 2) 配置环境变量（填入您的 DeepSeek API Key）
cp .env.example .env

# 3) 安装前端依赖
cd apps/web && npm install
```

### 2. 数据预处理与模型训练（使用 PLSU 数据集）
将 PLSU 数据集放至 `data/raw/plsu/{img, Mask}` 后执行：

```bash
# 1) MediaPipe 21 关键点对齐预处理（生成 512×512 规范化 ROI 与 train/val/test 划分）
python -m palm_core.data.preprocess_plsu

# 2) 训练轻量 ResNet34-UNet 并自动评估测试集、导出 ONNX
python -m palm_core.training.train --epochs 35 --batch-size 8

# 3) 端到端可视化验证（生成四宫格拓扑+分类验证图）
python scripts/verify_pipeline.py
```

### 3. 启动全栈服务

**Windows 一键启动**：
```powershell
.\scripts\dev.ps1
```

**或分终端启动**：
```bash
# 后端 API（http://127.0.0.1:8000，Swagger 文档：/docs）
uvicorn app.main:app --app-dir apps/api --host 127.0.0.1 --port 8000 --reload

# 前端开发服务（http://localhost:5173）
cd apps/web && npm run dev
```

### 4. 运行测试
```bash
pytest -v
```

---

## 实测基准指标（PLSU 1,039 张数据集）

- **MediaPipe 规范化对齐成功率**：`1,036 / 1,039`（**99.71%**，Train 777 / Val 155 / Test 104）
- **轻量 ResNet34-UNet（25.04M 参数，ONNX 95.5 MB）**：
  - 验证集：`IoU = 0.6277`、`F1 = 0.7713`（Precision `0.7183`，Recall `0.8327`）
  - 独立测试集（104 张）：`IoU = 0.6227`、`F1 = 0.7675`（Precision `0.7259`，Recall `0.8141`）
- **单图耗时（本地 CPU ONNX + DeepSeek）**：对齐 `~25 ms` + 分割 `~170 ms` + 拓扑拆解 `~18 ms`（纯视觉耗时约 **214 ms**），DeepSeek 视觉+几何主线分类 `~1.5 s`，报告润色 `~3.2 s`。
- **拓扑拆解 + DeepSeek 主线分类抽检**：真实拍照样张 + 7 张独立测试集样张（涵盖断线、交叉、双层副纹、竖直事业线）**8/8 全部准确区分主线**。

---

## 免责声明
本项目提取的掌纹几何特征与手相解读文本仅用于计算机视觉算法研究与传统文化趣味参考，不构成任何医疗、心理或决策建议。
