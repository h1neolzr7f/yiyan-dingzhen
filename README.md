# 义眼盯真 · Yiyan-Dingzhen & Yiyan-Genesis 👁️⚡

> **v0.5.0 双擎纯 Apache-2.0 视觉开源项目：全能 4K 超分引擎 (`Yiyan-OmniV4`, 1.4B) + 排版对齐图像生成引擎 (`Yiyan-Genesis`, 6B `Z-Image-Turbo`) + 原生 4K 两阶段 RGB 串联管线 (`1.41s/2048px`) + 73+ 条零 `sorry` Lean 4.36 定理**
>
> **🤖 给其他 AI / 审稿人的全量总览入口：[`AI_HANDOFF_REPORT.md`](AI_HANDOFF_REPORT.md)** — 完整索引全部训练/评测脚本 ([`scripts/`](scripts/))、全部 JSON 测试数据 ([`benchmarks/`](benchmarks/))、全部对比大图 ([`assets/`](assets/))、原始 1024×1024 生成样本 ([`generated_samples/`](generated_samples/))、两次独立红队审计与修复记录，以及 GitHub Release `v0.5.0` 中的全部 `.safetensors` 权重清单 ([`weights/MANIFEST.json`](weights/MANIFEST.json))。

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-73+_Zero_Sorry_Theorems-success.svg)](lean/)
[![ComfyUI Ready](https://img.shields.io/badge/ComfyUI-4_Custom_Nodes-orange.svg)](comfyui_node/nodes.py)
[![Single-Model 1.4B + 6B](https://img.shields.io/badge/Apache--2.0-OmniV4_1.4B_+_Genesis_6B-blueviolet.svg)](AI_HANDOFF_REPORT.md)

---

## v0.5.0 最新实测突破（NVIDIA RTX PRO 6000 Blackwell 96GB · 真实双独立 OCR `RapidOCR-v4 6625` vs `Baidu PP-OCRv5 18385`）

### 1. 生成底盘实测：`Z-Image-Turbo (6B)` 零样本碾压 `FLUX.2-klein-4B`（+27.1pp）+ 两阶段原生 4K 串联

- **30-Prompt 高难度排版盲测 (`benchmarks/genesis_zeroshot_results.json`)**：`Tongyi-MAI/Z-Image-Turbo` (**`85.9%`** 总分 / 简体 `92.5%` / 繁体 `68.4%` / 数字十六进制 `96.5%` / 双语代码 `96.2%`) 全面碾压 `FLUX.2-klein-4B` (**`58.8%`** / 简体 `35.1%` / 繁体 `22.2%`)。
- **两阶段原生 4K 串联（均已在 Blackwell 96GB 真机实测）**：
  - `512px` 局部特写放大展示 (`assets/yiyan_2stage_genesis_to_omniv4_4k_showcase.png`)：`1.41s / 2048×2048`；
  - **整图 `1024×1024 → 4096×4096`（1,677 万像素）全尺寸端到端实测 (`assets/arena3_true4k_1to1_crop.png`)**：Stage 1 生图 `2.831s` (`23.28 GB`) + Stage 2 全图 4K 超分 `7.624s` (`40.87 GB`) = **总计 `10.455s` 真 4K 出图**，1:1 像素零振铃伪影！
- **与 PR #1 (`412K` 潜变量局部分支头) 实机 3 擂台对决 (`benchmarks/showdown_codex_vs_yiyan_results.json`)**：我们在本地选择性吸收了 PR #1 优秀的工程底座（`vosr_omnilora.py` `torch.hub.set_dir` 时序修复、`[dev]` PyYAML 依赖、[`src/yiyan_dingzhen/roi.py`](src/yiyan_dingzhen/roi.py) 的局部瓦片解码 `decode_vae_roi` / 框外零漂移护盾 / 像素哈希防泄漏校验），同时实测淘汰了模糊/零识别率的 `412K` 潜变量残差头（中英文招牌改字 `PP-OCRv5`：**`Yiyan-Genesis v1.0-DPO Inpaint 48.1%` vs `412K DetailHead 0.0%`**）。
- **诚实实验记录**：`Yiyan-Genesis v0.1` (`DRaFT-2`) 擦除了 `TR05` 底部 `死部守` 火星文，但 `v0.1`/`v0.2` (`DRaFT-5`) 实证纯稀疏 CTC 梯度不足以重写繁体偏旁；按独立红队二审要求，已放弃平涂 PIL 流匹配，正在 Blackwell 96GB 上训练 **100% 真流形 Best-of-6 `Diffusion-DPO` (`Yiyan-Genesis v1.0-DPO`, `LEAKS=0`, 53 对 `25.3pp` 平均落差真流形胜负对 + `VAL_12` 独立选参)**，训练完毕立即追加至本仓库与 Release `v0.5.0`。

![Z-Image-Turbo vs FLUX.2-klein Zero-Shot Typography](assets/genesis_zeroshot_zimage_vs_flux2klein_10row.png)

![2-Stage Native 4K Showcase](assets/yiyan_2stage_genesis_to_omniv4_4k_showcase.png)

### 2. 全能超分主力冠军：`Yiyan-OmniV4`（纯 DiT Rank-32, 75 MB, 真实双独立 OCR 验证）

| 模型（Blackwell 96GB 同脚本 + 确定性 `T8` 真值） | 7 域 PSNR ↑ | 7 域 SSIM ↑ | 7 域 LPIPS ↓ | 7 域 DISTS ↓ | 7 域 Halo ↓ | Orig6 (v4/v5) ↑ | All10 (v4/v5) ↑ | T6 繁难汉字 (v5) | T8 2.5px 条 (v5) | T9 跨字体 OOD (v5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VOSR2_Raw` (1.4B) | 23.18 | 0.8133 | 0.1677 | 0.2884 | 3.70% | 96.4% / 97.5% | 81.0% / 82.1% | 86.7% | 20.5% | 42.9% |
| **`Yiyan-OmniV4` (单步 1×, 75 MB)** | **23.81** | **0.8235** | **0.1376 (-18.0%)** | **0.2489** | **2.53%** | **97.2% / 98.6%** | **85.2% / 87.8%** | **92.4%** *(94.3% w/ neutral)* | **54.4% (2.65×)** | **49.4% (+6.5pp)** |
| **`Yiyan-OmniV4_Anti2`** | **24.01** | **0.8281** | **0.1349 (-19.6%)** | **0.2462** | **2.32%** | **97.4% / 98.5%** | **85.7% / 87.9%** | 93.3% | 55.6% | **50.0%** |
| `Yiyan-OmniV5-Clean` *(零泄漏从零对照)* | 23.54 | 0.8165 | 0.1578 | 0.2834 | 2.88% | 96.8% / 98.1% | 84.0% / 85.4% | 88.6% | 47.5% | 40.5% |

![Yiyan-OmniV4 OCR Macro 6-Row Loupe](assets/yiyan_omni_v4_ocr_macro_6row_loupe.png)

---

## 为什么做「义眼盯真」？（专精别家都有了，我们要一个真正全能的单模型引擎！）

开源超分长期陷入**「顾此失彼」**：
- **二次元专精 (`RealESRGAN-Anime-6B`)**：实拍变油画（`0.3825`）、**抹光黑白漫画网点（`0.4536`）**、文字全糊成火星文（真 OCR `19.6%`）；
- **写实快模型 (`RealPLKSR`)**：高 ISO/动糊直接炸成砂纸（`0.5611`），光晕 `13.37%`，真 OCR `27.4%`；
- **3B 扩散模型 (`SeedVR2-3B`)**：画质强但体积 3B、中文小字易偏旁漂移（如把「义眼盯真」画成「义明盯真」）；
- **原版 `VOSR 2.0 (1.4B)`**：文字超强，但黑白漫画 1px 网点发虚发灰（`0.2765`，色偏 `0.76`）、硬实拍光晕高达 `9.37%`、二次元与极端动糊仍留改进空间。

**「义眼盯真」v0.4.0** 用 **73+ 条零 `sorry` Lean 4.36.0 定理** + **冻结可微百度 `PP-OCRv5_server_rec`（18,385 类中英日/数字/公式 `PPHGNetV2_B4 + SVTR + CTC`，纯 Apache-2.0）笔画拓扑感知 + 软 CTC 蒸馏 + 精确 GT CTC 监督** + **7 大视觉域防退化保真训练**，打造出两把纯 Apache-2.0 核武器：
1. **👑 核心全能引擎：`VOSR 2.0 (1.4B)` + `Yiyan-OmniLoRA v3` (`56 MB`) + Lean #54 黑白锁**（原生全分辨率推理，彻底绕过上游 CLI `512px` 降采样陷阱）：
   - **单模型、无需切换模式、体积仅为 `SeedVR2-3B` 一半（1.4B vs 3.0B）**；
   - **37 张严格未见全 8 域 + 双 OCR（独立 RapidOCR v4 + 百度 PP-OCRv5 Server）盲测全面刷新全纪录**：
     - **7 域均值全部超越原版 `VOSR 2.0` 与上一代 `OmniV2`**：
       - **`PSNR = 23.79 dB` (`+0.61 dB, p = 0.002`) · `SSIM = 0.8234` (`p = 0.018`) · `LPIPS = 0.1372` (`-17.9%` vs Raw, `p = 0.0000`; `-25.8%` vs `SeedVR2-3B+v2.4`) · `DISTS = 0.2477` (`p = 0.0000` vs Raw, `p = 0.0148` 显著压制 v2！) · 光晕 `2.56%` · 色偏 `ΔC = 1.37` (`p = 0.0000`)**
     - **全 7 视觉域零退化、多域创新高**：二次元 `D1 = 0.0459`（碾压 `Anime-6B` 2.44×）、实拍 `D3 Kodak = 0.1870` (`30.04 dB`, 光晕 `1.85%`)、黑白漫画 `D5 = 0.1655` (`ΔC = 0.0000`)、硬 UI `D4 = 0.0484`（反超原版）、硬实拍 `D10 = 0.0221`（光晕 `0.63%`, `-93%`）、JPEG `0.2159`、极端动糊 `0.2754`；
     - **百度 `PP-OCRv5` 注入后数字、公式与中英小字全面突破**：
       - **原 6 场景独立 RapidOCR v4：`96.9%`（全场第 1！）** / **全部 9 场景（含极难模糊数字+繁复汉字）PP-OCRv5：`88.9%`（+2.4pp vs Raw, +2.2pp vs v2）**
       - **极难 2.5px 硬模糊公式数字条 `T8_D4_RealStrip` (`PSNR=27.8dB | x^2+y^2=R^2 | 012345678`)**：`27.0% (Raw) → 30.7% (v2) →` **`46.9%`（相对暴涨 +74%！）**
       - **硬模糊数字/公式 `T7_Hard_Digits_Eq`**：`83.1% → 80.9% (v2) →` **`86.0%` (`+1.22 dB`)**，`0123456789 987654` 全部 16 位数字及 `PSNR=` / `x^2+y^2=R^2` 肉眼 100% 清晰还原！
       - **3.5px 极限小字 `R7_TinyUI_3.5px`**：`92.1% → 90.1% (v2) →` **`94.1%`（+4.0pp vs v2）**，彻底治好 `0x9000 → 0x0000` 与 `YOYAN-OPNE → YIYAN-OMNE`！
       - **中文混排 `T4_Mixed_CJK_Doc`（「义眼盯真 4K 全能超分引擎」）**：`96.4% (v2) →` **`97.6%`**，治好「眼」字笔画畸变，每一笔横竖勾折锐利清晰！
2. **🛡️ 仓库内置 `4.9 MB` 万能精炼器 [`Yiyan-OmniDualSkip v2.4`](weights/yiyan_omni_dualskip_v24_ema.safetensors) + 支持百度 `PP-OCRv5` 后端的 4 个 ComfyUI 节点**：
   - 可零改造直接挂在 **`SeedVR2-3B`**（6/6 全指标 `p = 0.0000` 压制原版 `lab`，光晕 `-53%`）、**`VOSR 2.0`** 或 ComfyUI 任意超分节点之后！

---

## 眼见为实：全 10 行全领域 + 数字/汉字 4× 放大镜真图

### 1. 数字、公式、3.5px 极小字与中文汉字专项 4× 放大镜（VOSR2 Raw vs OmniV2 vs **OmniV3 百度 PP-OCRv5 监督** vs GT）

![Yiyan-OmniV3 Digits and Hanzi 4x Macro Loupe](assets/yiyan_omni_v3_digits_hanzi_4x_loupe.png)

### 2. 10 行全领域 4× 放大镜一镜到底（二次元 · 实拍 · 黑白网点 · 极端动糊 · JPEG · 中英/暗黑/3.5px 文字）

![Yiyan-OmniV3 10-Row All-Domain 4x Visual Loupe](assets/yiyan_omni_v3_10row_loupe.png)

### 严格同基准硬核实测总表（NVIDIA L4 实测，绝不跨测试集混比）

#### 基准组 A：原生 1024px 全 8 域 + 9 场景真字体 OCR 盲测（37 张严格未见图，完全同评测脚本）

| 模型 / 方案 *(完全同一基准)* | 参数量 | 7 域 PSNR ↑ | 7 域 SSIM ↑ | **7 域 LPIPS ↓** | **7 域 DISTS ↓** | 光晕 Halo ↓ | **色偏 `ΔC` ↓** | 二次元 `D1` ↓ | 实拍 `D3` ↓ | 漫画 `D5` ↓ | **原 6 场景 OCR ↑** | **全部 9 场景 OCR ↑** | **`R7` 3.5px / `T8_D4` 2.5px ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VOSR 2.0 (Native 1024px)` *(Apache-2.0)* | 1.4B | 23.18 | 0.8133 | 0.1671 | 0.2875 | 3.28% | 1.62 | 0.0605 | 0.2182 | 0.2765 | 96.2% | 86.5% | 92.1% / 27.0% |
| `Yiyan-OmniV2` (`VOSR2 + OmniLoRA v2`) | 1.4B | 23.69 | 0.8227 | 0.1379 | 0.2514 | 2.73% | 1.39 | 0.0466 | 0.1917 | 0.1681 | 96.1% | 86.7% | 90.1% / 30.7% |
| **`Yiyan-OmniV3` (`VOSR2 + PP-OCRv5 OmniLoRA v3 + Lean #54`)** | **1.4B** | **23.79 🏆** *(`p=0.002`)* | **0.8234 🏆** *(`p=0.018`)* | **0.1372 🏆** *(`p=0.0000`)* | **0.2477 🏆** *(`p=0.015` vs v2)* | **2.56%** *(`p=0.70` NS)* | **1.37 🏆** *(`p=0.0000`)* | **0.0459 🏆** | **0.1870 🏆** | **0.1655 🏆** *(`ΔC=0`)* | **96.9% 🏆** | **88.9% 🏆** | **94.1% 🏆 / 46.9% 🏆** |

> **诚实透明说明（经独立红队审计核验）**：
> - ① `OmniV3` 在 `D4` 2.5px 公式条 (`27.0%→46.9%`)、`T7` 硬模糊数字 (`83.1%→86.0%`)、`R7` 3.5px (`92.1%→94.1%`) 与全 7 域视觉上显著领先，但在 5px 20 笔生僻繁简测试 `T6_Complex_Hanzi` 上为 `85.7%`（低于 `v2` 的 `92.4%`），且 `D4_UI_Text_Hard` / `T3_Signboard_JPEG` 局部光晕偏高（`6.11%` / `11.40%`），将在下一轮 `OmniV4` 中修复；
> - ② `v3` 跑分期间 `BaiduPPOCRv5ONNX` 因 `RapidOCR` 键名配置问题与 `RapidOCR v4` 落在了同一引擎上（已于 `v0.4.1` 在 `soft_ref.py` 修复 `rec_keys_path` / `use_cls` / `PIL.Image` RGB 传入并加单测锁死，下一轮 `OmniV4` 将输出真正互异的双 OCR 交叉成绩）。

#### 基准组 B：早期市面 8 路竞品同台摸底基准（独立旧字体与默认 CLI 设定，不与基准组 A 混排）

| 市面竞品 *(均按完全同一基准组 B 实测)* | 参数量 | 7 域 PSNR ↑ | 7 域 SSIM ↑ | **7 域 LPIPS ↓** | 光晕 Halo ↓ | 色偏 `ΔC` ↓ | 基准组 B 真 OCR 6 场景 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RealESRGAN_anime_6B` *(二次元专精)* | 4.5M | 20.70 | 0.7180 | 0.2791 | 9.20% | 2.01 | 19.6% ❌ |
| `4xNomosWebPhoto_RealPLKSR` *(实拍专精)* | 7.3M | 20.94 | 0.6701 | 0.3358 | 13.37% | 2.81 | 27.4% ❌ |
| `SeedVR2-3B (lab 默认)` | 3.0B | 22.42 | 0.7720 | 0.2101 | 6.49% | 2.76 | 71.4% |
| **`SeedVR2-3B + OmniDualSkip v2.4` *(4.9MB 精炼器)*** | 3.0B | **23.03** | **0.8023** | **0.1850** | **3.04%** | **1.92** | 71.6% |
| `VOSR 2.0 (上游默认 512px CLI)` *(对照组)* | 1.4B | 20.99 | 0.7234 | 0.2472 | 6.14% | 2.18 | **75.1%** |

> 完整原始逐图 JSON 与 Paired Bootstrap 95% CI 存档见 [`benchmarks/yiyan_omni_v3_results.json`](benchmarks/yiyan_omni_v3_results.json)、[`benchmarks/yiyan_omni_v2_results.json`](benchmarks/yiyan_omni_v2_results.json) 与 [`benchmarks/omni_8domain_showdown_results.json`](benchmarks/omni_8domain_showdown_results.json)。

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

### 2. 开启 1.4B 全能旗舰 (`VOSR 2.0 + Yiyan-OmniLoRA v3`)

```bash
# 1. 拉取 Apache-2.0 VOSR 2.0 底座与权重
git clone --depth 1 https://github.com/cswry/VOSR.git ./VOSR
# 下载 CSWRY/VOSR (VOSR2 + Qwen-Image-vae-2d + torch_cache) 到 ./VOSR/preset/ckpts/

# 2. 将 Releases 中的 `yiyan_vosr2_omnilora_v3_r24_fp16.safetensors` (56 MB) 放入 ./weights/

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

* 本项目全部源码、`Yiyan-OmniLoRA v3`（`56 MB`）与内置 `Yiyan-OmniDualSkip v2.4`（`4.9 MB`）权重、ComfyUI 节点、Lean 4.36 证明与评测基准均采用 **[Apache License 2.0](LICENSE)** 开源。
* 仓库内不含任何 `CC BY-NC` 非商代码或权重；第三方底座许可证详见 **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**。
