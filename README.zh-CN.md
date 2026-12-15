# AoE · 从两帧图像恢复机器人动作

[English](README.md) · [项目主页](https://lingwupro.github.io/AoE/?lang=zh) · [真机演示](https://lingwupro.github.io/AoE/?lang=zh#demos) · [模型权重](#3-选择权重并运行推理)

**Align Once, Evaluate Everywhere** 以同一套相机空间动作表示，连接机器人视频和可执行的末端运动。输入当前帧、一张未来帧及可选的起点状态，模型为每只手臂恢复起止投影位置、相对深度、空间旋转和夹爪状态。固定这套逆动力学模型，就能在相同的动作坐标系中评估来自不同任务与不同来源的图像对。

[论文 · What Limits Cross-Task Generalization in World Action Models?](https://arxiv.org/abs/2610.16641) · [全文](https://arxiv.org/pdf/2610.16641)

这套代码也可以用来训练世界模型。**VITA** 让同一个冻结的 AoE 分别读取真实录像和生成视频，将动作预测的差异传回视频模型。对于带有原生动作头的策略，部署时仍使用自己的动作头。

![论文图 5 中的 LIBERO 注意力示例](docs/media/libero.jpg)

## 1. 选择使用方式

| 想完成的事 | 应准备的输入 | 从这里开始 |
|---|---|---|
| 验证环境和标签几何 | Python 环境 | `python -m tools.example` 和 `python -m pytest -q` |
| 从两张照片恢复动作 | 一份权重、同视角 RGB 两帧、可选起点状态 | `python -m tools.predict` |
| 从视频恢复一段轨迹 | 固定起点图像、按时间排列的未来帧、同一起点状态 | 批量调用 `aoe_idm.inference.sample_canonical_action` |
| 从机器人记录制作训练集 | 两个时刻的末端位姿、夹爪状态、标定、手臂掩码 | `aoe_idm/canonical.py` |
| 适配新场景 | 初始化权重及按回合划分的训练与验证图像对 | `tools/train_teacher.py` |
| 分析动作误差 | 预测、动作标签、有效臂掩码 | `aoe_idm/metrics.py` 和 `tools/calibrate_confidence.py` |
| 让世界模型学习动作细节 | 视频模型、数据索引和 AoE-16fps | [Cosmos](aoe_guided_cosmos/)、[WAN2.2](aoe_guided_wan22/)、[Cosmos3-DROID](aoe_guided_cosmos3_droid/) |
| 为原生策略添加训练监督 | 策略底座、任务数据和 AoE-Native | [LingBot-VA](aoe_guided_lingbot/)、[FastWAM](aoe_guided_fastwam/) |
| 统计任务成功率 | 固定初始状态列表与模拟器回放结果 | [仿真回放](canonical_action/eval_sim/)、[评测工具](evaluation/) |

## 2. 安装和首次运行

支持 Python 3.10 及以上版本，以下流程在 Python 3.12 上测试。参考环境使用 PyTorch 2.8.0、torchvision 0.23.0、Transformers 4.57.3 和 Diffusers 0.38.0。GPU 环境先按设备匹配 PyTorch 与 torchvision，再安装项目。

```bash
git clone https://github.com/LingwuPro/AoE.git
cd AoE
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[test]' torch==2.8.0 torchvision==0.23.0 diffusers==0.38.0
python -m pytest -q
python -m tools.example --output data/example
```

示例生成两个独立的合成回合。第一张图的蓝点在横坐标 92，第二张图在 132，图像宽度是 224。标签中第一只手臂的水平位移为 `40 / 112`。这组数据可用于检查投影、文件读取、掩码和输出形状。也可以直接用仓库里的[倒水录像试跑](docs/guide.md#use-a-real-recording)。

## 3. 选择权重并运行推理

三种权重共享同一模型结构，选择其中一个文件即可独立推理。每份约 2.29 GB。以下均为逆动力学权重，世界模型与策略底座需按各子目录说明单独准备。后两种模型各自配有 `aoe_teacher_confidence.json`，用于读取对应数据域的校准值。

| 使用目标 | 版本 | 本地路径 |
|---|---|---|
| 通用图像对恢复及后续微调 | 基础模型 [AoE-Base](https://www.modelscope.cn/models/LingwuPro/AoE-Base) | `checkpoints/AoE-Base/aoe_base.pt` |
| 在统一帧率下抽取视频帧对 | 16 帧每秒对齐版 [AoE-16fps](https://www.modelscope.cn/models/LingwuPro/AoE-16fps) | `checkpoints/AoE-16fps/aoe_teacher_final.pt` |
| 沿数据原有的采样时间轴取帧 | 原生时序版 [AoE-Native](https://www.modelscope.cn/models/LingwuPro/AoE-Native) | `checkpoints/AoE-Native/aoe_teacher_final.pt` |

下载命令会核对大小和 SHA-256，支持断点续传。基础模型导出于第 112,000 步，另外两个版本分别在基础模型上继续训练 100,000 步。选择一份即可。

```bash
python -m tools.download AoE-Base
# 也可换成 AoE-16fps 或 AoE-Native
python -m tools.download AoE-Base --verify-only
```

用同一对帧验证读取、视觉编码与动作积分。默认有可用 CUDA 时使用 GPU，支持 BF16 的设备走 BF16，CPU 走 FP32。显式追加 `--device cpu` 可切到 CPU。

```bash
export CKPT=checkpoints/AoE-Base/aoe_base.pt
python -m tools.predict --checkpoint "$CKPT" \
  --start data/example/train_start_image.png \
  --future data/example/train_future_image.png \
  --state data/example/train_state.json \
  --steps 4 --seed 0 --output runs/example.json
```

输出 JSON 保存 `action`、`steps`、`seed`。`action[0]` 和 `action[1]` 为两只手臂的独立槽位。传入真实图片时替换两个图像文件，保持视角、裁剪和像素方向一致。`--state` 接收一个含 18 个有限浮点数的 JSON 数组，省略时采用全零状态。比较多个未来来源时保持当前帧、状态、种子和步数一致。

## 4. 读懂输入和预测

双路独立 DINOv3 ViT-L/16 分别编码当前帧与未来帧，网络内部将图像缩放至 224×224 并标准化。16 层动作 DiT 使用 32 个未来查询和两个手臂动作查询，分别接收对应手臂的状态。四步采样先计算一次视觉表征，再沿时间递增方向把高斯噪声积分为动作。

| 每臂切片 | 几何意义 | 使用方式 |
|---|---|---|
| `0:2` | 起点横纵坐标 | 对应当前帧，可同起始末端投影交叉检查 |
| `2:4` | 终点横纵坐标 | 还原为 `x=(u+1)W/2`、`y=(v+1)H/2` |
| `4` | 按焦距和平均深度缩放的深度增量 | 同一尺度下可跨相机比较，反算方法见下节 |
| `5:11` | 相对旋转矩阵前两列，逐列展开 | 用 `rotation_6d_to_matrix` 做正交化，以相对旋转左乘起始旋转 |
| `11` | 目标夹爪状态 | 评测函数默认按 0 为界，0/1 标签可设置 `--grip-threshold 0.5`，接入设备时按本体约定转换开闭指令 |

每只手臂的起点状态顺序为旋转 6 维、世界位置 3 维，两臂依次展开。单臂样本将有效臂放在固定槽位，另一个槽位状态填零，并由 `arm_mask` 指出参与训练和评测的手臂。预测保留双臂张量，应用端提取有效槽位。

## 5. 构造相机空间标签

设世界到相机的齐次变换为 E，内参为 K。位置经 E 变换后，投影取 `K·p_camera` 的前两维除以相机 z，再按图像宽高缩放。深度通道采用 `d=(z1-z0)·f/((z0+z1)/2)·z_scale/unit_px`，其中 `f=sqrt(abs(fx·fy))`。默认 `unit_px=80`、`z_scale=1`。已知正的起始深度时，令 `r=d·unit_px/(f·z_scale)`，按 `z1=z0·(2+r)/(2-r)` 反解，保留分母远离零且物理深度为正的样本。用 K 的逆矩阵反投影并用 E 的逆矩阵转回世界系。

提供的函数接收世界系绝对末端位姿。起点、终点位置形状均为 `[B,2,3]`，旋转为 `[B,2,3,3]`，夹爪和掩码为 `[B,2]`。处理一段视频时，`canonicalize_anchor_sequence` 将第零帧与其余各帧配对。裁剪后使用 `transform_uv` 同步更新投影坐标。

```python
import torch
from aoe_idm.canonical import CameraCalibration, canonicalize_pose_pair

K = torch.tensor([[200., 0., 112.], [0., 200., 112.], [0., 0., 1.]])
camera = CameraCalibration(K, torch.eye(4), 224, 224)
p0 = torch.tensor([[[-0.1, 0., 1.], [0., 0., 1.]]])
p1 = p0.clone()
p1[0, 0, 0] += 0.2
R = torch.eye(3).expand(1, 2, 3, 3)
action, state, mask = canonicalize_pose_pair(
    p0, p1, R, R, torch.ones(1, 2), camera, torch.tensor([[1., 0.]])
)
print(action.shape, state.shape, mask.shape)
```

## 6. 在 Python 中接入视频

输入 RGB 张量为 `[B,3,H,W]`，取值范围 [0,1]。同一批次的帧与起点状态使用一致的浮点精度。将当前帧重复 B 次，依次放入 B 个未来帧，就能生成相对于同一起点的 B 个预测。下面的单样本例子可以直接接上第 3 节运行。

```python
from pathlib import Path
import json
import os
import torch
from aoe_idm.inference import sample_canonical_action
from aoe_idm.teacher import FrozenAoETeacher
from tools.predict import read_rgb

root = Path("data/example")
device = torch.device("cpu")
dtype = torch.float32
model = FrozenAoETeacher.from_files(Path(os.environ["CKPT"]), device=device, dtype=dtype)
first = read_rgb(root / "train_start_image.png", device, dtype)
last = read_rgb(root / "train_future_image.png", device, dtype)
state = torch.tensor([json.loads((root / "train_state.json").read_text())], device=device, dtype=dtype)
action = sample_canonical_action(model, first, last, state, steps=4, seed=0)
print(action.shape, action[0, 0])
```

## 7. 准备真实帧对并继续训练

按原始回合划分 `train` 和 `val`，在每个分区内构造帧对，保证同一回合始终位于一个分区。推荐将图像和 NPZ 路径写成相对于清单目录的路径。运行 `head -n 1 data/example/pairs.jsonl` 可查看一条完整记录。每行是一份 JSON 对象。

| 内容 | 字段与形状 |
|---|---|
| 追踪来源 | `split`、`domain`、`task`、`episode_id` |
| 载入 RGB 帧 | `start_image`、`future_image` |
| 表示手臂几何 | `state[18]`、`canonical_action[2,12]`、`arm_mask[2]` |
| 批量存放数组 | 也可用 `sidecar_path` 指向 NPZ，`sidecar_index` 指定行号，数组名与三个数值字段同名 |

如果原始数据是 [dump_io](canonical_action/eval_sim/dump_io.py) 格式，包含固定外部相机的标定、图像和位姿，可以直接导出训练清单。下一步把 `--manifest` 指向生成的 `runs/pairs/pairs.jsonl` 即可。

```bash
python -m canonical_action.data.export_pairs \
  --train-root data/train_dumps --val-root data/val_dumps \
  --stride 5 --output runs/pairs
```

训练需要支持 BF16 的 CUDA 设备。训练使用线性流 `aτ=(1−τ)ξ+τa`，回归目标为 `a−ξ`。起止投影和夹爪组权重为 1，深度和旋转组为 0.5。默认以 0.5 概率将整条状态置零。下例是单机 8 卡微调配方，每卡 2 对帧、累积 4 次、全局 64 对帧，运行 1000 次优化器更新。将自己的清单放入 `data/pairs.jsonl`。

```bash
torchrun --standalone --nproc_per_node=8 -m tools.train_teacher \
  --bootstrap "$CKPT" --manifest data/pairs.jsonl --output runs/finetune \
  --steps 1000 --batch-size 2 --global-batch-size 64 --workers 4 \
  --warmup-steps 100 --learning-rate 2e-5 --state-dropout 0.5 \
  --eval-interval 250 --save-interval 250
```

查看 `runs/finetune/validation.jsonl` 中按域输出的指标。中间权重命名为 `aoe_teacher_step_250.pt` 等，最终权重为 `aoe_teacher_final.pt`。将 `CKPT` 切换到最终文件即可复用第 3 节。`--bootstrap` 从模型参数初始化新一轮优化。

## 8. 评估误差和校准置信度

建议先看终点像素偏差及其第 90 百分位，再看旋转角误差、深度偏差、夹爪准确率与 F1。像素偏差按 224 的输入尺寸计算，横纵分量分别统计。校准程序在五个流时间区间的中点统计真实验证帧对上的标准化残差。输出表按数据域和时间区间组织，为每只手臂的每个动作维度提供置信权重。

```bash
python -m tools.calibrate_confidence \
  --checkpoint runs/finetune/aoe_teacher_final.pt --manifest data/pairs.jsonl \
  --output runs/finetune/aoe_teacher_confidence.json --batch-size 8 --workers 4
tail -n 3 runs/finetune/validation.jsonl
```

## 9. 接入世界模型与原生策略

建议为每个模型创建独立的 Linux CUDA 环境，在对应子目录运行 `python -m pip install -e .. -e .`。按该目录 README 配置底座、数据目录、冻结教师及对应的置信度表。五个适配器共用 [AoE 核心](aoe_idm/)，详细的损失和梯度路径见 [VITA 说明](docs/align_once_evaluate_everywhere_contract.md)。

跨任务实验先按任务划分，再划分回合。RoboTwin 的 [两组任务](splits/) 需交换训练与评测角色，LIBERO-90 训练时剔除评测任务。公开模型卡给出了时间采样方式，未逐折列出训练来源。复现实验时应记录每折教师和校准数据的来源。

### 论文中的仿真结果

[表 1–4](https://arxiv.org/pdf/2610.16641#page=7) 使用冻结的 AoE 恢复动作。每个初始状态生成一段视频，表中为执行成功率（%）。LIBERO 和 RoboTwin 测试跨任务泛化，LIBERO-Plus 测试跨环境泛化。

| 未来画面来源 | LIBERO 均值 | LIBERO-Plus 总体 | RoboTwin Easy | RoboTwin Hard |
|---|---:|---:|---:|---:|
| 真实录像 | 57.0 | 47.0 | 65.3 | 60.7 |
| WAN2.2 | 0.3 | 0.5 | 1.9 | 1.3 |
| WAN2.2 + VITA | **47.0** | **29.9** | **59.6** | **40.4** |
| Cosmos | 0.4 | 0.4 | 1.6 | 1.1 |
| Cosmos + VITA | **51.7** | **30.3** | **57.7** | **36.4** |

[表 6](https://arxiv.org/pdf/2610.16641#page=8) 直接评测策略自身的动作头。加入 VITA 后，FastWAM 在 LIBERO-Plus 上由 51.5% 提升到 55.9%，LingBot-VA 从 35.1% 提升到 47.2%。[五段真机录像](https://lingwupro.github.io/AoE/?lang=zh#demos) 单独展示各次操作过程。

## 10. 引用论文

```bibtex
@article{zhao2026aoe,
  title={What Limits Cross-Task Generalization in World Action Models?},
  author={Zhao, Chen and Ye, Zipeng and Lin, Yihan and Xie, Yuchen and Zhang, Jing},
  journal={arXiv preprint arXiv:2610.16641},
  year={2026}
}
```

模型卡注明三个权重使用 Apache 2.0。第三方代码、数据和模型分别遵循各自的条款，详见[依赖与许可说明](README.md#acknowledgments-and-terms)。
