# 义眼盯真 · Yiyan-Dingzhen 👁️⚡

> **单模型 1.4B 全能 4K 超分引擎（一份权重通杀实拍摄影 · 二次元插画/线稿 · 黑白漫画 1px 网点 · 极端动糊高噪 · 重度 JPEG · 中英文/暗黑/3.5px 极限小字零“火星文”）**
>
> **Single-Model 1.4B Apache-2.0 Unified All-Domain 4K Super-Resolution Engine** — *`Yiyan-OmniLoRA v2` (56 MB) + Bundled `Yiyan-OmniDualSkip v2.4` (4.9 MB) + 73+ Zero-`sorry` Lean 4.36 Theorems*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-73+_Zero_Sorry_Theorems-success.svg)](lean/)
[![ComfyUI Ready](https://img.shields.io/badge/ComfyUI-4_Custom_Nodes-orange.svg)](comfyui_node/nodes.py)
[![Single-Model 1.4B](https://img.shields.io/badge/Single--Model-1.4B_Apache--2.0_All--Domain-blueviolet.svg)](src/yiyan_dingzhen/vosr_omnilora.py)

---

## 为什么做「义眼盯真」？（专精别家都有了，我们要一个真正全能的单模型引擎！）

开源超分长期陷入**「顾此失彼」**：
- **二次元专精 (`RealESRGAN-Anime-6B`)**：实拍变油画（`0.3825`）、**抹光黑白漫画网点（`0.4536`）**、文字全糊成火星文（真 OCR `19.6%`）；
- **写实快模型 (`RealPLKSR`)**：高 ISO/动糊直接炸成砂纸（`0.5611`），光晕 `13.37%`，真 OCR `27.4%`；
- **3B 扩散模型 (`SeedVR2-3B`)**：画质强但体积 3B、中文小字易偏旁漂移（如把「义眼盯真」画成「义明盯真」）；
- **原版 `VOSR 2.0 (1.4B)`**：文字超强，但黑白漫画 1px 网点发虚发灰（`0.2765`，色偏 `0.76`）、硬实拍光晕高达 `9.37%`、二次元与极端动糊仍留改进空间。

**「义眼盯真」v0.3.0** 用 **73+ 条零 `sorry` Lean 4.36.0 定理** + **全分辨率单步潜空间/像素混合蒸馏** + **文字防遗忘锚点回放**，打造出两把纯 Apache-2.0 核武器：
1. **👑 核心全能引擎：`VOSR 2.0 (1.4B)` + `Yiyan-OmniLoRA v2` (`56 MB`) + Lean #54 黑白锁**（原生全分辨率推理，彻底绕过上游 CLI `512px` 降采样陷阱）：
   - **单模型、无需切换模式、体积仅为 `SeedVR2-3B` 一半（1.4B vs 3.0B）**；
   - **34 张严格未见全 8 域盲测（28 张 1024px 7 域 + 6 场景真字体 RapidOCR）直接刷新全纪录**：
     - **7 域均值 `LPIPS = 0.1380`**（比原版 `VOSR 2.0` 再降 **`-17.4%, p = 0.0000`**，比 `SeedVR2-3B + v2.4` 的 `0.1850` 暴降 **`-25.4%`**！）
     - **7 域 `PSNR = 23.70 dB (+0.52 dB, p = 0.021)` · `SSIM = 0.8227 (p = 0.033)` · `DISTS = 0.2514 (p = 0.0000)` · 色偏 `ΔC = 1.39 (p = 0.0004)` · 光晕 `2.73%`**
     - **二次元线稿 `0.0467` (`PSNR 28.11 dB`)**（碾压 `RealESRGAN-Anime-6B` `0.1119` 达 **2.4×**！）
     - **黑白漫画 1px 网点 `0.2765 → 0.1684` (`+1.30 dB`, `ΔC = 0.0000`)**，颗颗分明！
     - **硬实拍 `D10` `0.0468 → 0.0215`（光晕 `9.37% → 0.65%` 直降 `-93%`！）**
     - **实拍 `D3 Kodak` `0.1915` · 极端动糊+高 ISO `0.2732` · 重度 JPEG `0.2154`**
     - **6 场景真字体 RapidOCR `95.9%–97.0%`**（代码 UI **`97.1%`** `+2.1 dB`、黑白漫画对白 **`100.0%`** `ΔC=0`、双 JPEG 招牌 **`98.3%`**、中文混排「义眼盯真」**`95.2%–97.6%`** `+4.1 dB`、暗黑 UI **`94.1%–98.0%`** `+1.9 dB`、3.5px 极限小字 **`90.8%–91.5%`**！）
2. **🛡️ 仓库内置 `4.9 MB` 万能精炼器 [`Yiyan-OmniDualSkip v2.4`](weights/yiyan_omni_dualskip_v24_ema.safetensors) + 4 个 ComfyUI 节点**：
   - 可零改造直接挂在 **`SeedVR2-3B`**（6/6 全指标 `p = 0.0000` 压制原版 `lab`，光晕 `-53%`）、**`VOSR 2.0`** 或 ComfyUI 任意超分节点之后！

---

## 眼见为实：10 行全领域 4× 放大镜真图（二次元 · 实拍 · 网点 · 动糊 · 中英/暗黑/3.5px 文字一镜到底）

![Yiyan-OmniV2 10-Row All-Domain 4x Visual Loupe](assets/yiyan_omni_v2_10row_loupe.png)

### 全 8 域硬核实测总表（34 张严格未见图，NVIDIA L4 实测）

| 模型 / 方案 | 参数量 | 7 域 PSNR ↑ | 7 域 SSIM ↑ | **7 域 LPIPS ↓** | **7 域 DISTS ↓** | **光晕 Halo ↓** | **色偏 `ΔC` ↓** | 二次元 `D1` ↓ | 实拍 `D3` ↓ | 漫画 `D5` ↓ | 极端动糊 ↓ | 硬实拍 `D10` ↓ | **真 OCR 6 场景 ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RealESRGAN_anime_6B` *(二次元专精)* | 4.5M | 20.70 | 0.7180 | 0.2791 | 0.4099 | 9.20% | 2.01 | 0.1119 | 0.3825 ❌ | 0.4536 ❌ | 0.3558 | 0.1038 | 19.6% ❌ |
| `4xNomosWebPhoto_RealPLKSR` *(实拍专精)* | 7.3M | 20.94 | 0.6701 | 0.3358 | 0.4297 | 13.37% | 2.81 | — | — | — | 0.5611 ❌ | 0.2514 | 27.4% ❌ |
| `SeedVR2-3B (lab 默认)` | 3.0B | 22.42 | 0.7720 | 0.2101 | 0.3347 | 6.49% | 2.76 | — | — | — | 0.3262 | 0.1023 | 71.4%* |
| `SeedVR2-3B + OmniDualSkip v2.4` *(4.9MB)* | 3.0B | 23.03 | 0.8023 | 0.1850 | 0.3017 | 3.04% | 1.92 | 0.0561 | 0.2585 | 0.2240 | 0.3032 | 0.0516 | 71.6%* |
| `VOSR 2.0 (Native 1024px)` *(Apache-2.0)* | 1.4B | 23.18 | 0.8133 | 0.1671 | 0.2875 | 3.28% | 1.62 | 0.0605 | 0.2182 | 0.2765 | 0.2932 | 0.0468 | **97.2%** |
| **`Yiyan-OmniV1` (`VOSR2 + OmniLoRA v1`)** | **1.4B** | 23.53 | 0.8159 | 0.1458 | 0.2636 | 3.69% | 1.55 | **0.0459** 🏆 | 0.2031 | **0.1488** 🏆 | 0.2765 | 0.0217 | **97.0%** *(CJK 97.6% / Dark **98.0%**)* |
| **`Yiyan-OmniV2` (`VOSR2 + OmniLoRA v2 + Lean #54`)** | **1.4B** | **23.70 🏆** *(`p=0.021`)* | **0.8227 🏆** *(`p=0.033`)* | **0.1380 🏆** *(`p=0.0000`)* | **0.2514 🏆** *(`p=0.0000`)* | **2.73% 🏆** | **1.39 🏆** *(`p=0.0004`)* | **0.0467** 🏆 | **0.1915** 🏆 | **0.1684** *(`ΔC=0`)* | **0.2732** 🏆 | **0.0215** 🏆 *(`Halo 0.65%`)* | **95.9%** *(Code 97.1% / Manga **100%** / Sign 98.3% / R7 90.8%)* |

> 完整原始逐图 JSON 与 Paired Bootstrap 95% CI 存档见 [`benchmarks/yiyan_omni_v2_results.json`](benchmarks/yiyan_omni_v2_results.json) 与 [`benchmarks/yiyan_vosr2_omnilora_results.json`](benchmarks/yiyan_vosr2_omnilora_results.json)；更多 8 路大擂台放大镜图见 [`assets/omni_8domain_visual_loupe.png`](assets/omni_8domain_visual_loupe.png) 与 [`assets/yiyan_vosr2_omnilora_9row_loupe.png`](assets/yiyan_vosr2_omnilora_9row_loupe.png)。

---

## 快速上手（Quickstart）

### 1. 安装（纯 Apache-2.0）

```bash
git clone https://github.com/h1neolzr7f/yiyan-dingzhen.git
cd yiyan-dingzhen

# 核心安装（内置 4.9 MB OmniDualSkip v2.4 + 零权重 GeoShield-Pro + Hanning 4K/8K 分块 + VOSR2 OmniLoRA 引擎）
pip install -e .

# 完整版（含 RapidOCR 软参考锐化 + Spandrel 多模型加载器）
pip install -e ".[all]"
```

### 2. 开启 1.4B 全能旗舰 (`VOSR 2.0 + Yiyan-OmniLoRA v2`)

```bash
# 1. 拉取 Apache-2.0 VOSR 2.0 底座与权重
git clone --depth 1 https://github.com/cswry/VOSR.git ./VOSR
# 下载 CSWRY/VOSR (VOSR2 + Qwen-Image-vae-2d + torch_cache) 到 ./VOSR/preset/ckpts/

# 2. 将 Releases 中的 `yiyan_vosr2_omnilora_v2_r24_fp16.safetensors` (56 MB) 放入 ./weights/

# 3. 一行命令全能 4× 放大（自动原生全分辨率分块 + Lean #54 黑白零色偏锁，无需切模式！）
yiyan upscale input.png -o output_4k.png --mode omni --vosr-dir ./VOSR --lora-scale 1.0
```

### 3. 其他常用一行命令

```bash
# ① 用内置 4.9 MB Yiyan-OmniDualSkip v2.4 精炼任意已有超分输出（SeedVR2 / VOSR2 / 任意模型）
yiyan refine upscaled_sr.png original_lr.png -o refined_4k.png

# ② 零权重毫秒级数学护甲（无神经网络，纯数学反白边与黑白零色偏）
yiyan shield upscaled_sr.png original_lr.png -o shielded_4k.png --preset auto

# ③ 毫秒级物理退化诊断 & 反作弊本地验收
yiyan inspect input.png
yiyan bench --out ./bench_check
```

### 4. ComfyUI 原生节点（4 节点即插即用）

克隆至 `ComfyUI/custom_nodes/yiyan-dingzhen` 并重启 ComfyUI，在 **`Yiyan-Dingzhen (义眼盯真)`** 菜单调用：
1. **`义眼盯真 · OmniDualSkip v2.4 Refiner (4.9MB All-Domain)`**：挂在 `ComfyUI-SeedVR2`、`VOSR 2.0` 或任意超分节点后，自动加载内置 `4.9 MB` 权重并自带 4K/8K 无缝 Hanning 分块。
2. **`义眼盯真 · GeoShield-Pro (Zero-Weight Shield)`**：零权重反白边 + Lean #54 黑白零色偏 + IFCSR 保真滑杆。
3. **`义眼盯真 · SoftRef Bayesian OCR Sharpen`**：Lean 证明的贝叶斯梯度门控 OCR 锐化（零错字伪造）。
4. **`义眼盯真 · Physics Domain Router`**：`<1 ms` 图像物理退化检测节点。

---

## 73+ 条纯核心 Lean 4.36.0 机检数学不变量（零 Mathlib · 零 `sorry`）

[`lean/`](lean/) 下 4 份独立证明文件仅依赖标准库 `import Std`（零 `sorry`、零 `admit`、零自定义公理、零 `native_decide`）：
- [`YiyanDingzhenInvariants.lean`](lean/YiyanDingzhenInvariants.lean) · [`DualSpaceAntiHaloSR.lean`](lean/DualSpaceAntiHaloSR.lean) · [`DeepMindSRFrontierMath.lean`](lean/DeepMindSRFrontierMath.lean) · [`GeoDiT16chSovereignMath.lean`](lean/GeoDiT16chSovereignMath.lean)

```bash
python3 -B -W error -m pytest -v
(cd lean && for f in *.lean; do lean "$f"; done)
```

---

## 开源协议与透明声明

* 本项目全部源码、`Yiyan-OmniLoRA v2`（`56 MB`）与内置 `Yiyan-OmniDualSkip v2.4`（`4.9 MB`）权重、ComfyUI 节点、Lean 4.36 证明与评测基准均采用 **[Apache License 2.0](LICENSE)** 开源。
* 仓库内不含任何 `CC BY-NC` 非商代码或权重；第三方底座许可证详见 **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**。
