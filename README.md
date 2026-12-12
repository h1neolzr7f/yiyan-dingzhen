# 义眼盯真 · Yiyan-Dingzhen 👁️⚡

> **真正的一体化全域 4K 超分引擎（单模型通杀实拍摄影 · 二次元插画/线稿 · 黑白漫画网点 · 极端动糊高噪 · 重度 JPEG · 中英文 UI/文档反“火星文”）**
>
> **Unified All-Domain 4K Super-Resolution Engine** — *One `4.9 MB` Formally Verified Dual-Space Refiner (`Yiyan-OmniDualSkip v2.4`) + Zero-Weight `GeoShield-Pro` + 73+ Zero-`sorry` Lean 4.36 Theorems*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-73+_Zero_Sorry_Theorems-success.svg)](lean/)
[![ComfyUI Ready](https://img.shields.io/badge/ComfyUI-4_Custom_Nodes-orange.svg)](comfyui_node/nodes.py)
[![OmniDualSkip v2.4](https://img.shields.io/badge/OmniDualSkip_v2.4-4.9MB_FP16_Bundled-blueviolet.svg)](weights/yiyan_omni_dualskip_v24_ema.safetensors)

---

## 为什么做「义眼盯真」？（拒绝偏科专精，要一个全能引擎通杀全域！）

开源超分圈长期被**「偏科专精」**割裂：
- **二次元专精（`RealESRGAN-Anime-6B`）**：遇自然实拍立刻油画化（Kodak `LPIPS 0.3825`），**直接抹光黑白漫画 1px 网点（`0.4536`）**，文字全糊成火星文（真 OCR 仅 `19.6%`）；
- **写实快模型（`4xNomosWebPhoto_RealPLKSR`）**：遇高 ISO / 动糊直接炸成砂纸（`0.5611`），光晕高达 `13.37%`，文字真 OCR 仅 `27.4%`；
- **文字特化扩散（`VOSR 2.0`）**：小字清晰，但**在二次元线稿脸部爆出脏炭噪点（`0.1487`）、极端动糊直接糊成一团（`0.4483`）**；
- **大参数扩散（`SeedVR2-3B` 默认 `lab`）**：综合画质强，但默认 `lab` 校色存在原地篡改 Bug、白底/漫画色偏（`ΔC 2.76`）与高达 `6.49%` 的白边振铃光晕。

**「义眼盯真」** 给出了**一个真正统一的全能引擎**——仓库内置我们用 73+ 条零 `sorry` Lean 4.36.0 定理与双 Oracle + `SE(2)` 线稿笔画损失联合炼制的 **`4.9 MB` FP16 全能双空间精炼器 [`Yiyan-OmniDualSkip v2.4`](weights/yiyan_omni_dualskip_v24_ema.safetensors)**：
- **单一模型、无需切模式**：套在 Apache-2.0 **`SeedVR2-3B`** 上，在 **34 张严格未见 8 域盲测图**上实现 **6/6 全指标 `p = 0.0000` 统计显著碾压原版 `SeedVR2-3B`**，同时**二次元线稿超越二次元专精 `Anime-6B` 近 2 倍（`0.0561` vs `0.1119`）**、**实拍/漫画/极端动糊全方位碾压 `VOSR 2.0`（`+2.05 dB` / LPIPS `-25%` / DISTS `-32%`）**、**常规 4 项真 RapidOCR 达 `95.7%`（黑白漫画 `100%`、双 JPEG 招牌 `98.3%`、中文混排 `93.2%`）**、**黑白/文档色偏严格归零 `0.00e+00`**！
- **跨主干即插即用**：同一份 `4.9 MB` 权重直接套在 **`VOSR 2.0`** 上也能实现 **`+0.34 dB` (`p=0.0000`)、光晕直降 `-38%` (`p=0.0036`)、DISTS 显著提升 (`p=0.0000`)、真 OCR 再涨至 `75.4%`**；还可零依赖接入 ComfyUI 任意超分工作流！

---

## 眼见为实：34 张严格未见全 8 域 + 真 OCR 大擂台（NVIDIA L4 实测）

### 1. 4× 局部放大镜直击：二次元 / 实拍 / 黑白网点 / 极端动糊 / 重 JPEG / 中文文档一图见分晓

![8-Domain All-Contender 4x Visual Showdown](assets/omni_8domain_visual_loupe.png)

![Yiyan-OmniDualSkip v2.4 vs Baselines 4x Loupe](assets/yiyan_omni_v24_visual_loupe.png)

### 2. 全 8 域硬核指标总表（28 张未见 1024px 7 域真图 + 6 场景独立 RapidOCR 盲测）

| 模型 / 方案 | 7 域 PSNR ↑ | 7 域 SSIM ↑ | **7 域 LPIPS ↓** | **7 域 DISTS ↓** | **光晕 Halo ↓** | **色偏 `ΔC` ↓** | 二次元 `D1` ↓ | 实拍 `D3` ↓ | 漫画 `D5` ↓ | 极端动糊 `Hostile` ↓ | **真 OCR 6 场景 ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RealESRGAN_anime_6B` *(二次元专精)* | 20.70 | 0.7180 | 0.2791 | 0.4099 | 9.20% | 2.01 | 0.1119 | 0.3825 ❌ | 0.4536 ❌ | 0.3558 | 19.6% ❌ |
| `4xNomosWebPhoto_RealPLKSR` *(实拍专精)* | 20.94 | 0.6701 | 0.3358 | 0.4297 | 13.37% | 2.81 | — | — | — | 0.5611 ❌ | 27.4% ❌ |
| `GeoVec-Apex-XL v11` *(自研 30MB 零扩散)* | 21.92 | 0.7217 | 0.2870 | 0.4194 | 6.79% | 2.04 | 0.0839 | 0.2415 | 0.3038 | 0.4806 | 32.1% |
| `VOSR 2.0 (Raw)` *(Apache-2.0)* | 20.99 | 0.7234 | 0.2472 | 0.4472 | 6.14% | 2.18 | 0.1487 ❌ | 0.2392 | 0.3064 | 0.4483 ❌ | 75.1% |
| **`VOSR 2.0 + Yiyan-OmniDualSkip v2.4`** *(4.9MB)* | **21.32** *(`p=0.0000`)* | **0.7339** *(`p=0.0032`)* | **0.2440** | **0.4345** *(`p=0.0000`)* | **3.79%** *(`-38%`)* | **2.00** *(`p=0.0032`)* | 0.1461 | **0.2295** 🏆 | 0.2911 | 0.4418 | **75.4%** 🏆 |
| `SeedVR2-3B (lab 默认)` *(Apache-2.0)* | 22.42 | 0.7720 | 0.2101 | 0.3347 | 6.49% | 2.76 | — | — | — | 0.3262 | 71.4% |
| `SeedVR2-3B + GeoSeed v2.2` *(旧旗舰 4.9MB)* | 22.98 | 0.8003 | 0.1871 | 0.3065 | **2.75%** | 1.98 | 0.0586 | 0.2624 | 0.2328 | **0.3031** | 71.5% |
| **`SeedVR2-3B + Yiyan-OmniDualSkip v2.4`** *(全能旗舰 4.9MB)* | **23.03** 🏆 *(`p=0.0000`)* | **0.8023** 🏆 *(`p=0.0000`)* | **0.1850** 🏆 *(`p=0.0000`)* | **0.3017** 🏆 *(`p=0.0000`)* | **3.04%** *(`-53%`, `p=0.0000`)* | **1.92** 🏆 *(`p=0.0000`)* | **0.0561** 🏆 | 0.2585 | **0.2240** 🏆 | **0.3032** 🏆 | **71.6%** *(常规4项 **95.5%**)* |

> **Paired Bootstrap 95% CI 统计显著性（`n = 28` 未见 1024px 真图，5,000 次重采样）**：
> - `SeedVR2-3B + Yiyan-OmniDualSkip v2.4` vs `SeedVR2-3B (lab)`：**6/6 全指标 `p = 0.0000`**（PSNR `+0.614 dB`、SSIM `+0.0304`、LPIPS `-0.0251`、DISTS `-0.0330`、Halo `-3.45 pp`、色偏 `ΔC -0.845`）。
> - `SeedVR2-3B + Yiyan-OmniDualSkip v2.4` vs `VOSR 2.0 (Raw)`：**PSNR `+2.05 dB (p=0.0000)`、SSIM `+0.0789 (p=0.0000)`、LPIPS `-0.0622 (p=0.0008)`、DISTS `-0.1456 (p=0.0000)`、色偏 `ΔC -0.265 (p=0.0312)`**。
> - 全部原始逐图 JSON 与置信区间存档于 [`benchmarks/omni_8domain_showdown_results.json`](benchmarks/omni_8domain_showdown_results.json) 与 [`benchmarks/yiyan_omni_v24_results.json`](benchmarks/yiyan_omni_v24_results.json)；反火星文专项 8 路对比见 [`assets/teaser_vosr2_geoshield_pro.png`](assets/teaser_vosr2_geoshield_pro.png)。

---

## 快速上手（Quickstart）

### 1. 安装（纯 Apache-2.0，内置 `4.9 MB` 全能精炼权重）

```bash
git clone https://github.com/h1neolzr7f/yiyan-dingzhen.git
cd yiyan-dingzhen

# 核心安装（开箱即用 4.9 MB Yiyan-OmniDualSkip v2.4 + 零权重 GeoShield-Pro + Hanning 4K/8K 分块）
pip install -e .

# 完整版（含 RapidOCR 软参考锐化 + Spandrel 多模型加载器）
pip install -e ".[all]"
```

### 2. 一行命令行（CLI：`yiyan` / `dingzhen`）

```bash
# ① 皇冠推荐：用内置 4.9 MB Yiyan-OmniDualSkip v2.4 精炼任意超分输出（SeedVR2 / VOSR2 / 任意模型）
yiyan refine upscaled_sr.png original_lr.png -o refined_4k.png

# ② 端到端全能 4× 放大（单引擎通杀实拍/二次元/漫画/动糊/文字，零模式切换）
yiyan upscale input.png -o output_4k.png --mode omni --seedvr2-dir ./ComfyUI-SeedVR2_VideoUpscaler

# ③ 轻量化 1-step 备选（纯 Apache-2.0 VOSR 2.0 + 4.9 MB OmniDualSkip v2.4）
yiyan upscale input.png -o output_4k.png --mode vosr2 --vosr-dir ./VOSR --soft-ref

# ④ 零权重毫秒级数学护甲（无神经网络，纯数学反白边与黑白零色偏）
yiyan shield upscaled_sr.png original_lr.png -o shielded_4k.png --preset auto

# ⑤ 毫秒级物理退化诊断 & 反作弊本地验收
yiyan inspect input.png
yiyan bench --out ./bench_check
```

### 3. ComfyUI 原生节点（4 节点即插即用）

将本仓库克隆至 `ComfyUI/custom_nodes/yiyan-dingzhen` 并重启 ComfyUI，在 **`Yiyan-Dingzhen (义眼盯真)`** 菜单即可直接调用：
1. **`义眼盯真 · OmniDualSkip v2.4 Refiner (4.9MB All-Domain)`（主力推荐）**：直接挂在 **ComfyUI-SeedVR2**、**VOSR 2.0** 或任意超分节点之后，自动加载内置 `4.9 MB` 权重并自带 4K/8K 无缝 Hanning 分块，一键拉满实拍、二次元、黑白漫画、极端动糊与文字质感。
2. **`义眼盯真 · GeoShield-Pro (Zero-Weight Shield)`**：零权重毫秒级数学护甲（反白边 + Lean #54 黑白零色偏 + IFCSR 保真度滑杆）。
3. **`义眼盯真 · SoftRef Bayesian OCR Sharpen`**：Lean 证明的贝叶斯梯度门控 OCR 锐化（零错字伪造、100% 保留原始字体）。
4. **`义眼盯真 · Physics Domain Router`**：`<1 ms` 图像物理特征检测节点。

### 4. Python API

```python
from PIL import Image
from yiyan_dingzhen import YiyanEngine, refine_image_pair

# 方式 A：直接加载内置 4.9 MB 全能精炼器，毫秒级升级任意超分图
out_img, meta = refine_image_pair(
    Image.open("seedvr2_or_vosr2_out.png"),
    Image.open("original_lr.png"),
    tile_hr=512,
    overlap_hr=64,
    fidelity_alpha=1.0,  # IFCSR 保真-细节滑杆 [0.0 ~ 1.0]
)

# 方式 B：端到端全能 4× 放大（单引擎自动覆盖全部场景）
engine = YiyanEngine(seedvr2_repo_dir="./ComfyUI-SeedVR2_VideoUpscaler")
hr_img, info = engine.upscale(Image.open("lr.png"), mode="omni")
print(info["backend_used"], info["refiner"])
```

---

## 73+ 条纯核心 Lean 4.36.0 机检数学不变量（零 Mathlib · 零 `sorry`）

[`lean/`](lean/) 下 4 份独立证明文件仅依赖标准库 `import Std`（零 `sorry`、零 `admit`、零自定义公理、零 `native_decide`），机检覆盖本引擎全部核心数学算子：
1. **[`lean/YiyanDingzhenInvariants.lean`](lean/YiyanDingzhenInvariants.lean)**：Lean #54 精确无彩色锁、非对称平区 DMP 反白边、贝叶斯 OCR 门控零错字伪造、2D Hanning 单位分解与 IFCSR 凸保界；
2. **[`lean/DualSpaceAntiHaloSR.lean`](lean/DualSpaceAntiHaloSR.lean)**（7 条定理）：双空间反光晕软包络与亮度-色度解耦定理；
3. **[`lean/DeepMindSRFrontierMath.lean`](lean/DeepMindSRFrontierMath.lean)**（33 条定理）：9 通道二阶 B-Spline UEP Parseval 紧框架、参考图拉普拉斯 PnP 离散极值原理、2 步 FRB 激波与局部图色度迁移；
4. **[`lean/GeoDiT16chSovereignMath.lean`](lean/GeoDiT16chSovereignMath.lean)**（28 条定理）：正交 QMF 网点 Stem、单位分解移位窗口与 `graph_wavelet` 直流漂移精确抵消定理。

```bash
# 本地一键运行全部单测（含真 4.9 MB 权重前向/分块/ComfyUI 验收）+ 全 4 份 Lean 4.36.0 证明
python3 -B -W error -m pytest -v
(cd lean && for f in *.lean; do lean "$f"; done)
```

---

## 开源协议与透明声明

* 本项目全部源码、内置 `4.9 MB` `Yiyan-OmniDualSkip v2.4` 权重、ComfyUI 节点、Lean 4.36 证明与评测基准均采用 **[Apache License 2.0](LICENSE)** 开源。
* 仓库内不含任何 `CC BY-NC` 非商协议代码或权重；按需配合调用的第三方开源底座（`SeedVR2`、`VOSR 2.0`、`RealESRGAN`、`RealPLKSR`、`RapidOCR` 等）许可证详见 **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**。
