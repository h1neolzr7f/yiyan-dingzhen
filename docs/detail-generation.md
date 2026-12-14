# 从 OmniV4 到可控生图 · 实验方案与操作手册

**当前决策是先验证局部生成能力，暂停大规模预训练。** 版本 1 研究一个问题。固定构图、底图和噪声，只换局部文字指令，能否得到两个都正确、其他区域不动的结果？以二次元服饰、发饰、徽章和商品标识为首批任务。单纯锐化、放大倍率和局部截图都无法回答这个问题。

## 已交付的模型

1. 用 Z-Image-Turbo 生成 512 或 1024 的方形草图，也可直接读一张草图。两套 VAE 之间通过 RGB 传递。当前框由使用者指定，尚无自动布局器。
2. 复用 VOSR2 的 Qwen 2D VAE、DINOv2 和叠加现有 V4 LoRA 的 LightningDiT。它们全程冻结。全画布使用一份噪声，每个 512 图块读取自己的视觉条件。分别融合单步速度和末层 token。
3. 用框内视觉特征、基础潜变量、框内坐标及覆盖率形成查询，向冻结的多语 MiniLM token 做交叉注意力。最后卷积零初始化。默认宽度 96 时新增 **412,528** 个可训练参数，此数不含任何冻结模块。训练仅更新这个头。
4. 同一草图的 A、B 共享前向结果。令基础潜变量为 `z₀ = ε − u`，框内结果为 `zᵢ = z₀ + M·Δᵢ`。损失为两份目标的覆盖率加权 Smooth L1 加上 `0.5 × MAE((zA − zB), (gtA − gtB))`。后项专门约束换指令造成的变化，降低模型忽略文字的收益。
5. 生成多个版本时，每次仅重解码与框相交的 VAE 图块。最终框外复制自同种子基础图。评测额外做完整解码，单独报告合成前漂移。硬贴回能保证框外像素不变，接缝和画风仍要盲评。

入口见 [命令行](../src/yiyan_dingzhen/detail/__main__.py)、[骨干与分块](../src/yiyan_dingzhen/detail/backend.py)、[局部模型](../src/yiyan_dingzhen/detail/model.py)、[训练](../src/yiyan_dingzhen/detail/experiment.py) 和 [评分](../src/yiyan_dingzhen/detail/metrics.py)。生成只加载一份第一阶段模型，生成草图后释放，再加载超分后端。当前采用原版 Z-Image-Turbo 作为冻结前端，不自动叠加 Genesis DPO。DPO 的 [30 条结果](../benchmarks/yiyan_genesis_v10_dpo_results.json) 单独保留。

## 先在 CPU 复现

以下命令在仓库根目录的 Bash 中运行。每次使用新的输出目录。可用 `python -m yiyan_dingzhen.detail` 替代 `yiyan-detail`。

```bash
python -m pip install -e ".[dev]"
python -B -W error -m pytest -v
python scripts/detail_smoke.py --out work/bytes
```

默认不下载预训练模型。可选的多语实验用真实 MiniLM，首次需要下载权重。

```bash
python -m pip install "transformers>=4.57,<5" "huggingface-hub>=0.34,<1"
python scripts/detail_smoke.py --minilm --out work/lang
```

| 已做检查 | 结果 | 解释范围 |
| --- | --- | --- |
| CPU 训练 | [记录](../benchmarks/detail_cpu_minilm.json) 中 24 组训练、6 组验证、6 组测试，100 步，验证损失 0.4884 → 0.0736 | 96 像素红蓝圆盘，视觉后端使用双三次插值和可逆像素重排 |
| 同图换词 | 英文同义改写 6/6，中文直述 6/6，含两个颜色和排除关系的中文 0/6 | 复用同一批 6 组图。不能证明复杂语义、角色一致性或真实画质 |
| 上游接口 | 缩小并随机初始化的 LightningDiT 和 Qwen 2D VAE，在 CPU 上对照 512×512 和 768×512，最终两种尺寸的最大绝对差均为 0 | 视觉编码器用测试替身。检查分块、零初始化、局部解码和反向梯度 |
| 完整 V4 与真实竞品 | 待运行 | 无可发布的真实细节适配器、2K/4K 质量、12GB 适配或提速数据 |

此处 **hold** 是预期结果。即使合成任务全对，也不能进入竞争力结论。CPU 复现环境为 Python 3.12、PyTorch 2.8.0+cpu、torchvision 0.23.0、Transformers 4.57.6、Diffusers 0.37.1。MiniLM 固定版本写在模型和结果文件中。

## 准备上游与正式权重

选择兼容显卡驱动的 PyTorch 与 torchvision 配对，安装本项目可选依赖。建议独立环境。下面仅在执行下载与 GPU 命令时使用网络及相应算力。

```bash
python -m pip install -e ".[detail,dev]"
git clone https://github.com/cswry/VOSR.git work/VOSR
VOSR="$PWD/work/VOSR"
git -C "$VOSR" checkout 516f292b99cf23c76fdc33351e86dc4f97711fe8
python scripts/verify_detail_vosr.py --vosr "$VOSR"
```

最后一条是可选的 CPU 接口校验。若已配置同版本 VOSR，可直接指定其目录。正式实验使用支持 BF16 的 CUDA GPU。

```bash
hf download CSWRY/VOSR --include 'VOSR2/*' 'Qwen-Image-vae-2d/*' 'torch_cache/*' \
    --local-dir "$VOSR/preset/ckpts"
V4="$PWD/weights/yiyan_vosr2_omnilora_v4_r32_fp16.safetensors"
curl -fL "https://github.com/h1neolzr7f/yiyan-dingzhen/releases/download/v0.5.0/$(basename "$V4")" -o "$V4"
echo "1cab7b35e23dd3fd59962dffb1866d27d2f34b87ef412d1cc587a88be7eabb4e  $V4" | sha256sum -c -
export TORCH_COMPILE_DISABLE=1
MODEL=(--backend v4 --vosr "$VOSR" --v4 "$V4")
```

上游在首次加载 DINOv2 时可能需要访问 Torch Hub。请核对 [VOSR 目录说明](https://github.com/cswry/VOSR/tree/516f292b99cf23c76fdc33351e86dc4f97711fe8) 和 [本仓库发布清单](../weights/MANIFEST.json)。适配器路径必须精确匹配 V4 的 SHA-256，缺文件会报错。`raw` 对照显式禁用 V4。第一个实验禁用编译以缩短调试周期。性能对比统一编译设置、精度、显卡和预热次数。

### 最小 GPU 通路检查

```bash
yiyan-detail fixtures --out work/gpu-fixtures --size 512 --counts 8 2 2
yiyan-detail train "${MODEL[@]}" --data work/gpu-fixtures/pairs.jsonl \
    --out work/gpu-check --steps 20 --every 10 --cache 10
yiyan-detail eval "${MODEL[@]}" --data work/gpu-fixtures/pairs.jsonl \
    --adapter work/gpu-check/adapter.safetensors --out work/gpu-validation
```

这轮只验证环境、路径、显存和梯度。若选中 step 0，说明训练还没超过原始超分结果。先查损失和样本再扩量。缓存只保留训练区域，小显存可设 `--cache 0`。程序不调用外部付费 API。

## 真实数据与防泄漏

`pairs.jsonl` 每行一组，文件名相对清单目录，`box` 为最终输出图的左、上、右、下，右下端不含。真实后端的图像短边至少 512，宽高均为 16 的倍数，草图宽高分别是输出的四分之一。

```json
{"id":"pin-042","group":"character-17","split":"train","source":"real","draft":"draft/042.png","target_a":"a/042.png","target_b":"b/042.png","box":[830,360,974,502],"text_a":"黑色发带上的金色五角星","text_b":"黑色发带上的金色月牙"}
```

- 一份没有答案的草图对应两张严格对齐的目标图。用同一份可编辑原稿分别导出两个版本和中性底图。避免从 A 图直接缩小当草图，也不要将独立采样的两幅整图配成一对。优先用无损 PNG。
- 同一个角色、模板或原图的衍生版本共用 `group`。训练、验证、测试按组切分。程序检查所有拆分的分组、解码后像素哈希、标识唯一性、框外一致性与目标差异。相似构图、同源变体和提示词泄题仍须人工抽查。
- `source` 取 `synthetic` 或 `real`。合成样本不得改标。训练前确定完整清单，包括留出的测试图。训练按验证损失保存最优权重，测试集只在数据校验和最终评估中使用。清单或图像变化会触发哈希不匹配。
- 第一轮建议 200 组训练、40 组验证，测试至少 100 个独立来源。测试分配到同色异形、同形异材质、近似文字、复杂背景四类，各 25 组。额外单列排除、左右与数量指令。100 组是技术筛查规模，不能证明全面领先。

缺少训练对时，可用 [局部重绘脚本](../scripts/detail_inpaint.py) 以现有中性高分辨率底图生成合成候选。`recipe.jsonl` 每行格式如下，`base` 指向无目标细节的底图。仅允许 `train` 和 `val`。

```json
{"id":"boot-001","group":"outfit-01","split":"train","base":"neutral/01.png","box":[320,256,448,384],"text_a":"金色五角星刺绣","text_b":"银色月牙刺绣"}
```

```bash
python scripts/detail_inpaint.py --recipe work/recipe.jsonl --out work/bootstrap
```

人工筛掉无差别、缝合、文字错误及错位样本，在同一目录补充独立的真实验证与测试记录。把最后的清单放在 `work/data/pairs.jsonl`，保持相对路径有效。教师生成数据和教师本身的输出不充当独立测试真值。

## 训练与生图

```bash
DATA=work/data/pairs.jsonl
yiyan-detail check --data "$DATA"
yiyan-detail train "${MODEL[@]}" --data "$DATA" --out work/fit \
    --seed 42 --steps 600 --every 100 --lr 0.0005 --width 96
HEAD=work/fit/adapter.safetensors
yiyan-detail eval "${MODEL[@]}" --data "$DATA" --adapter "$HEAD" --split val --out work/val
yiyan-detail generate "${MODEL[@]}" --adapter "$HEAD" --seed 42 \
    --prompt '日系赛璐璐插画，居中的成年女性，黑色发带，浅灰背景' \
    --size 512 --box 830 360 974 502 --detail '金色五角星发饰' --detail '银色月牙发饰' \
    --out work/variants
```

示例框需与实际位置匹配。可先查看 `draft.png`，用 `--draft work/variants/draft.png` 替换 `--prompt` 和 `--size`，调整坐标再运行。`base.png` 和各 `variant-*.png` 使用相同噪声及构图。`--size 1024` 对应整图 4096 输出。框每次仅一个，可重复 `--detail`。单进程内复用视觉特征，下次命令重新编码。`generation.json` 分开记录前端、加载、基础图、各次局部编辑耗时及 PyTorch 峰值已分配显存。

## 对照与决策

冻结超参后再执行以下命令。`raw` 必须重新训练相同结构的头，唯一计划变化是卸下 V4。保持训练步数和每次评估的种子一致。不要根据阶段性测试结果继续选参。

```bash
yiyan-detail train --backend raw --vosr "$VOSR" --data "$DATA" --out work/raw-fit \
    --seed 42 --steps 600 --every 100 --lr 0.0005 --width 96
yiyan-detail eval --backend raw --vosr "$VOSR" --data "$DATA" \
    --adapter work/raw-fit/adapter.safetensors --split test --out work/raw-test
yiyan-detail eval "${MODEL[@]}" --data "$DATA" --adapter "$HEAD" --split test --out work/base-test
python scripts/detail_inpaint.py --data "$DATA" --eval-dir work/base-test --out work/inpaint
```

[PiD](https://github.com/nv-tlabs/PiD) 作为外部解码对照。按所用 VAE 的接口从同一前端保存或编码匹配的输入潜变量，独立运行官方解码器。若只有 RGB 草图，则标注 VAE 重编码，不混报原生潜变量路径。纯放大方法对 A、B 使用同一张输出，其配对分天然受限。另用有文字控制的局部重绘和去 V4 版本评估真正的竞争力。每组外部输出均为 `<id>-a.png` 与 `<id>-b.png`，尺寸必须一致。外部结果的来源、同输入和耗时仍需核对，程序不会自动下载或代跑 PiD。

```bash
yiyan-detail eval "${MODEL[@]}" --data "$DATA" --adapter "$HEAD" --split test \
    --raw-control work/raw-test --inpaint work/inpaint --pid work/pid --blind --out work/final
```

[评测实现](../src/yiyan_dingzhen/detail/evaluate.py) 保存逐组输出、种子、分辨率和 `results.json`。只把 `blind/` 交给盲评者，答案在同级 `private_key.json`。建议至少三人独立记录指令符合度、整体审美、边缘接缝。盲评顺序使用固定伪随机数，适用于内部复核。

| 问题 | 检验和处理 |
| --- | --- |
| 模型真的使用文字吗 | 同图同噪声比 A/B，并与无头、文本清零、互换指令对比。A/B 都正确才记 1。对照答对一边仍记 0 |
| 怎样判定正确 | 仅在两张目标任一通道相差至少 8/255 的像素上评分。相对正确图 MAE 至多为两目标距离的一半，同时须比错误图近至少目标距离的 10%。另报整框 MAE，防止只改少数像素 |
| 怎样防止刷样本 | 先求同组均值，再给各组等权。对组间配对差做 2,000 次 bootstrap，报告 95% 区间。该指标适合严格配准的图，创作自由度和美感另看盲评 |
| 怎样防止偷偷改脸 | 比较完整解码的框外 MAE 和硬贴回后的最大误差。后者需为 0，前者与接缝仍须检查 |
| 何时值得继续 | 建议的严格筛选条件为真实 V4、独立测试至少 100 组、短边至少 2048、对照齐全。对各对照配对正确率提高至少 20 个百分点，区间下界大于 0，整框误差不回退。否则标为 `hold` |
| 怎样判断实用价值 | 通过筛选后仅进入 `needs_blind_and_cost_review`。同机预热 3 次、至少 30 次计时，报告中位数、P95、首张与再改 5 次总成本。评测命令为检查漂移会解码全图，局部交互速度以 generate 命令为准。建议全图盲评不退步，单位合格稿成本下降至少 50% 后才扩量 |

若与 raw 持平，就没有证明 V4 的独特贡献。若只会换颜色，优先补同色异形、双对象属性调换、中文否定的训练对。若框内潜变量表达不足，下一轮先比较在最后两层 DiT 注入小型注意力分支的收益。只有局部质量和实际成本都过关，才投入小型草图前端、联合训练视觉中间表示和跨图参考条件。通用文生图、3B 总参数与 12GB 显存属于后续研究目标。
