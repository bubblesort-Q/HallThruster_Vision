# HallVision 1.0.0

霍尔推力器视觉分析工程骨架。项目面向轴向端面放电环/亮斑监测，提供从视频或
摄像头输入到 ROI、语义分割、特征提取、状态诊断和结果落盘的完整链路，并为
Jetson Orin Nano 和未来侧视羽流模型预留扩展边界。

> 仓库不包含原始视频、标注、模型权重或实验产物。数据与权重通过本地目录或
> 环境变量注入，避免把大文件和敏感实验数据提交到 Git。

## 功能概览

| 模块 | 能力 |
| --- | --- |
| 输入 | 视频文件、图片序列、USB/CSI 摄像头 |
| ROI | 固定坐标、归一化坐标、拉伸、letterbox |
| 推理 | 可替换 U-Net 与 DINOv2 适配器 |
| 分析 | 环、亮斑、椭圆几何、亮度、颜色和时序逐帧特征 |
| 诊断 | `off/on/uncertain` 运行状态与参考分布异常检测 |
| 输出 | 语义掩码、概率图、CSV、JSONL、汇总 JSON、MP4 |
| 部署 | PyTorch 桌面运行；TensorRT/Jetson 部署接口已规划 |

## 重要范围说明

当前 1.0.0 骨骼实现的是**轴向端面**任务。侧视羽流的喷流锥分割、发散角、
喷流长度和真实尺度换算需要独立的数据、模型及相机标定，不能直接复用端面模型。

## 工程结构

```text
HallThruster_Vision_1.0.0/
├── .github/                  CI、Issue 与 PR 模板
├── configs/examples/         可提交的配置模板
├── data/                     数据目录规范，不提交原始数据
├── docs/                     架构、数据、模型和部署文档
├── models/                   本地权重目录规范，不提交二进制权重
├── scripts/                  环境检查和模型导出工具
├── src/hallvision/           正式运行时代码
│   ├── models/               分割模型适配器
│   ├── config.py             配置解析与校验
│   ├── roi.py                ROI 和坐标映射
│   ├── features.py           分割特征
│   ├── diagnosis.py          状态和异常诊断
│   ├── pipeline.py           主流程编排
│   └── cli.py                命令行入口
├── training/test1_plume/     侧视羽流训练实验
└── tests/                    单元测试和契约测试
```

详细设计见 [系统架构](docs/architecture.md)。

## 安装

推荐 Python 3.10–3.12。CUDA 版 PyTorch 应优先按照目标机器的 CUDA 版本安装，
之后再安装本项目。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

离线环境可避免 pip 构建隔离访问网络：

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

## 准备本地资产

模型文件不进入 Git：

```text
models/
├── checkpoints/
│   ├── axial-endface-unet.pt
│   └── axial-endface-dinov2-decoder.pt
├── pretrained/
│   └── dinov2_vits14_pretrain.pth
└── upstream/
    └── dinov2/
```

复制环境变量模板并修改成本机路径：

```bash
cp .env.example .env
```

当前实现读取系统环境变量，不会自动加载 `.env` 文件。可使用 IDE、PowerShell、
bash profile 或部署脚本注入这些变量。

```powershell
$env:HALLVISION_UNET_CHECKPOINT = "D:\models\axial-endface-unet.pt"
$env:HALLVISION_SAMPLE_VIDEO = "D:\datasets\thruster.avi"
```

配置中的 `${VARIABLE}` 会在加载时展开。未设置的变量会触发明确错误，而不是
静默回退到本机绝对路径。

## 快速运行

```bash
# 检查运行环境
hallvision doctor

# 校验配置
hallvision validate-config --config configs/examples/axial-endface-unet.example.json

# 离线处理前 100 帧
hallvision analyze \
  --config configs/examples/axial-endface-unet.example.json \
  --source /path/to/video.avi \
  --max-frames 100

# 摄像头实时显示，按键 q 或 Esc 退出
hallvision analyze \
  --config configs/examples/axial-endface-unet.example.json \
  --source 0 \
  --display
```

## 异常诊断校准

先在稳定 ON 工况下运行一段视频，再用得到的特征建立参考分布：

```bash
hallvision calibrate \
  --config configs/examples/axial-endface-unet.example.json \
  --features runs/<run-id>/frames.csv \
  --output refs/axial-endface-reference.json
```

将 `HALLVISION_REFERENCE_PROFILE` 指向该文件。未校准时系统会明确输出
`diagnostic_state=uncalibrated`，不会伪造健康结论。

## 输出目录

```text
runs/<timestamp>_<source>_<config>/
├── frames.csv
├── frames.jsonl
├── summary.json
├── preview.mp4
├── previews/
└── masks/
```

`summary.json` 包含模型信息、输入元数据、吞吐、P50/P95 推理延迟、状态统计和
特征分布，便于实验复现和部署验收。

## 测试

```bash
python -m pytest
python -m ruff check src tests
```

## 贡献

提交前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。使用 `feat/`、`fix/`、
`docs/` 等分支前缀，并在 PR 中附上验证命令和结果。

## 许可证

仓库所有者尚未确定最终开源许可证。在公开发布前应补充 `LICENSE` 文件并按
实际情况更新 `pyproject.toml`。
