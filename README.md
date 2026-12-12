# 义眼盯真 · Yiyan-Dingzhen 👁️⚡

> **全域高保真 4K 超分引擎与反“火星文”数学护甲**（实拍摄影 · 二次元插画/线稿 · 黑白漫画网点 · UI/中英文文档与招牌）
>
> **Verified Multi-Domain 4K Super-Resolution & Anti-Martian Text Shield** — *Photos · Anime/Lineart · B&W Manga Halftones · UI/CJK/Latin Typography*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-Zero_Sorry_Invariants-success.svg)](lean/YiyanDingzhenInvariants.lean)
[![ComfyUI Ready](https://img.shields.io/badge/ComfyUI-3_Custom_Nodes-orange.svg)](comfyui_node/nodes.py)

---

## 为什么做「义眼盯真」？（一眼拆穿超分圈的“假清晰”）

把一张带小字的截图、文档、漫画气泡或复杂实拍做 4× 放大，传统超分模型（`RealESRGAN`、`RealPLKSR`、`DAT`）往往能刷出不错的 `LPIPS` 分数，**但人眼放大一看，文字全糊成了鬼画符“火星文”、白底泛红泛黄、黑白漫画网点被抹平、高 ISO 噪图爆出砂纸伪影**！

**「义眼盯真」** 整合了 2026 最强商业友好开源超分底座（Apache-2.0 `VOSR 2.0` / CC-BY-4.0 `RealPLKSR` / BSD-3 `RealESRGAN-Anime-6B` & `RealESRGAN_x4plus`），并叠加**完全自研、带 Lean 4.36 机检证明的数学优化护甲（`GeoShield-Pro` + 贝叶斯 `SoftRef` + `Boundary-Aware Hanning` 4K/8K 无缝分块 + `<1 ms` 物理退化路由器）**，一次解决四大真实场景痛点：

| 真实场景 | 传统单模型死穴 | 义眼盯真 (`yiyan-dingzhen`) 解法 |
| :--- | :--- | :--- |
| **📄 中英文文档 / 代码 UI / 招牌** | `RealESRGAN` 真实 OCR 字准仅 **`23.7%`**（中文 **`2.2%`**），全是火星文 | **Apache-2.0 `VOSR 2.0` + `GeoShield-Pro` + 贝叶斯 `SoftRef`** → 真 OCR 字准飙至 **`92.8%`（常规 5 场景 `96.8%`、中文 `98.9%`、3px 极限小字 `0% → 74.2%`）** |
| **🎨 二次元插画 / 线稿 / 动漫** | 写实模型把赛璐璐涂成油画，或在线稿边缘爆出刺眼白边 Halo | **`anime` 专属护甲 + `RealESRGAN_anime_6B` / `VOSR 2.0`** → 保留鲜艳平涂色与 1px 清晰黑线，杜绝彩边振铃 |
| **📖 黑白漫画网点 / 对白气泡** | 扩散与 GAN 必带粉/黄底色偏，或把精细网点抹成一片白 | **Lean 定理 #54 精确无彩色锁** → 数学严格保证 **`bw_chroma_err == 0.00e+00`**，网点颗颗分明、对白字准 **`100.0%`** |
| **📸 实拍摄影（干净 / 模糊 / 重噪）** | `RealPLKSR` 极快（`18.8ms`）但遇高 ISO 直接炸成 `0.6669` 砂纸；`RealESRGAN` 干净图偏糊 | **`<1 ms` 物理退化路由**（Donoho-Johnstone MAD 噪声 + 8×8 JPEG 块检测）→ 干净/运动模糊秒走 `RealPLKSR`（`B0=0.1509`），重噪/Row-4 自动切稳健主干避雷 |

---

## 眼见为实：真实 NVIDIA L4 对比图与硬核数据

### 1. 终结“火星文”：6 大文字场景真 OCR 实测（独立 RapidOCR 评测，拒绝 LPIPS 假象）

![6-Scenario True OCR Readability Showdown](assets/teaser_vosr2_geoshield_pro.png)

| 模型 | 6 场景平均字准 ↑ | 5 常规场景字准 ↑ | 代码 UI (18px) | 中文混排文档 | 双 JPEG 招牌 | 黑白漫画对白 | R7 3px 极限小字 | 平均 Halo ↓ | 黑白/文档色偏 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LR Bicubic` | `54.7%` | `65.6%` | `59.1%` | `70.3%` | `81.3%` | `100.0%` | `0.0%` | `11.29%` | `1.57e-02` |
| `RealESRGAN_x4` (BSD-3) | `23.7%` ❌ | `28.4%` | `22.6%` | `2.2%` ❌ | `33.3%` | `83.9%` | `0.0%` ❌ | `4.94%` | `3.22e-01` ❌ |
| `4xNomosWebPhoto_RealPLKSR` | — | `38.8%` | `31.7%` | `18.7%` ❌ | `40.0%` | `89.3%` | — | `24.86%` ❌ | `1.49e-01` ❌ |
| `4xNomos8kDAT` (ViT) | — | `51.1%` | `43.5%` | `36.3%` ❌ | `57.3%` | `96.4%` | — | `14.28%` ❌ | `2.27e-01` ❌ |
| `VOSR 2.0 (Raw)` (Apache-2.0) | `92.9%` | `96.8%` | `96.8%` | `98.9%` | `98.7%` | `100.0%` | `73.6%` | `5.56%` | `2.75e-02` ⚠️ |
| **`VOSR 2.0 + GeoShield-Pro + SoftRef`** | **`92.8%`** | **`96.8%`** | **`96.8%`** | **`98.9%`** | **`98.7–100%`** | **`100.0%`** | **`74.2%`** 🏆 | **`4.91%`** 🏆 | **`0.00e+00`** 🏆 |

> 完整 8 路横向对比图见 [`assets/benchmark_8way_text_showdown.png`](assets/benchmark_8way_text_showdown.png)，原始逐图 JSON 见 [`benchmarks/`](benchmarks/)。

### 2. 全域实拍 / 二次元线稿 / 极端运动模糊+高 ISO / 黑白网点 4× 放大镜实测

![Multi-Domain 1024px Anime, Photo & Manga Benchmark](assets/benchmark_anime_photo_manga_1024px.png)

![6-Bucket Photo Row-4, Clean & B&W Manga Loupe](assets/benchmark_6bucket_loupe.png)

---

## 快速上手（Quickstart）

### 1. 安装（纯 Apache-2.0 Python 包）

```bash
git clone https://github.com/h1neolzr7f/yiyan-dingzhen.git
cd yiyan-dingzhen

# 轻量核心安装（含零权重 GeoShield-Pro 护甲、Hanning 4K/8K 分块、物理路由器）
pip install -e .

# 完整版（含 RapidOCR 软参考锐化 + Spandrel 多模型加载器）
pip install -e ".[all]"
```

> **推荐开启终极文字/全能底座 `VOSR 2.0`（Apache-2.0）**：
> ```bash
> git clone --depth 1 https://github.com/cswry/VOSR.git ./VOSR
> # 按 https://huggingface.co/CSWRY/VOSR 下载 VOSR2 权重到 ./VOSR/preset/ckpts/
> ```

### 2. 一行命令行（CLI：`yiyan` / `dingzhen`）

```bash
# ① 毫秒级物理诊断（自动判断黑白漫画 / 二次元 / 干净实拍 / 高噪重退化）
yiyan inspect input.png

# ② 万能零权重数学护甲（可直接套在 VOSR / SeedVR2 / RealESRGAN / RealPLKSR / DAT 任意输出后！）
yiyan shield upscaled_sr.png original_lr.png -o shielded_4k.png --preset auto

# ③ 全自动 4× 高清放大（自动分流 摄影 / 二次元 / 黑白漫画 / 文字文档，支持 4K/8K 无缝分块）
yiyan upscale input.png -o output_4k.png --mode auto --vosr-dir ./VOSR

# ④ 指定模式（anime 二次元 / photo 实拍 / manga 黑白漫画 / text 文档 / custom 自定义权重）
yiyan upscale anime_lr.png -o anime_4k.png --mode anime --tile 256 --overlap 32
yiyan upscale photo_lr.png -o photo_4k.png --mode custom --model /path/to/any_sr.safetensors

# ⑤ 运行反作弊真 OCR + Halo + B&W 零色偏本地验收测试
yiyan bench --out ./bench_check
```

### 3. ComfyUI 原生节点（零门槛即插即用）

直接将本仓库放入 `ComfyUI/custom_nodes/yiyan-dingzhen` 并重启 ComfyUI，即可在菜单 **`Yiyan-Dingzhen (义眼盯真)`** 找到 3 个节点：
1. **`义眼盯真 · GeoShield-Pro (Anti-Halo & Zero-Chroma)`**：挂在 ComfyUI 里**任何超分节点**之后，一键消除白底/黑白偏色、压制白边 Halo，自带 `auto / photo / anime / manga / text` 预设与 `IFCSR` 保真度滑杆。
2. **`义眼盯真 · SoftRef Bayesian OCR Sharpen`**：Lean 证明的贝叶斯梯度门控 OCR 锐化，零错字伪造、100% 保留原始字体。
3. **`义眼盯真 · Physics Domain Router`**：`<1 ms` 图像物理特征检测节点，自动输出推荐路由给条件工作流分流。

### 4. Python API

```python
from PIL import Image
from yiyan_dingzhen import YiyanEngine, shield_image_pair

# 方式 A：零权重护甲（毫秒级优化任意已有超分结果）
out_img, meta = shield_image_pair(
    Image.open("any_sr_output.png"),
    Image.open("original_lr.png"),
    preset="auto",          # auto | photo | anime | manga | text
    enable_soft_ref=True,   # Lean 定理 3 贝叶斯软参考 OCR 锐化
    fidelity_alpha=1.0,     # IFCSR 滑杆 [0.0=纯像素保真, 1.0=全细节]
)

# 方式 B：端到端全自动 4K 放大（含 Hanning 无缝分块 + 多领域路由）
engine = YiyanEngine(vosr_repo_dir="./VOSR")
hr_img, info = engine.upscale(Image.open("lr.png"), mode="auto", tile=256, overlap=32)
print(info["route_selected"], info["backend_used"])
```

---

## 纯核心 Lean 4.36.0 数学不变量（零 Mathlib · 零 `sorry`）

[`lean/YiyanDingzhenInvariants.lean`](lean/YiyanDingzhenInvariants.lean) 仅依赖标准库 `import Std`（零 `sorry`、零 `admit`、零自定义公理、零 `native_decide`），机检证明了本仓库 4 大核心算子不变量：
1. **`lean54_achromatic_zero_chroma_error` & `lean54_achromatic_idempotent`**：黑白/无彩色锁严格保证 `bw_chroma_err == 0` 且对灰度输入幂等。
2. **`asymmetric_dmp_flat_envelope_bound` & `asymmetric_dmp_stroke_passthrough`**：非对称平区 DMP 反白边在背景区严格锁死 `[lo, hi]` 零过冲，在高梯度笔画/二次元线稿区恒等直通绝不压灰。
3. **`softref_zero_hallucination_on_misread`**：当 OCR 误识导致参考梯度与观测梯度正交或反向时，贝叶斯门控严格归零，数学杜绝错字伪造。
4. **`hanning_2d_four_corner_partition_of_unity` & `ifcsr_slider_preserves_unit_interval`**：2D 边界感知 Hanning 四角重叠权重恒等于 `1`（零接缝），且 IFCSR 滑杆严格闭保 `[0, 1]`。

```bash
# 本地验证全部单测 + Lean 4.36.0 机检证明
python3 -B -W error -m pytest -v
(cd lean && lean YiyanDingzhenInvariants.lean)
```

---

## 开源协议与透明声明

* 本项目全部源码、ComfyUI 节点、Lean 4 证明与评测基准均采用 **[Apache License 2.0](LICENSE)** 开源。
* 仓库内不含任何 `CC BY-NC` 非商协议代码；按需调用的第三方开源权重（`VOSR 2.0`、`RealESRGAN`、`4xNomosWebPhoto_RealPLKSR`、`RapidOCR` 等）许可证详见 **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**。
