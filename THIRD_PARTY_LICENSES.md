# Third-Party Licenses & Attribution

**Yiyan-Dingzhen (`yiyan-dingzhen`)** itself is licensed under the **Apache License 2.0** (`LICENSE`).
All source code in `src/`, `comfyui_node/`, `lean/`, and `tests/` is original Apache-2.0 code written from scratch or cleanly derived from permissive open-source ideas. **Zero non-commercial (`CC BY-NC*`) source code or weights are bundled in this repository.**

Optional upstream open-source models and libraries that `yiyan-dingzhen` can orchestrate at runtime (downloaded on-demand by the user) are governed by their respective licenses:

| Upstream Project / Weights | Role in `yiyan-dingzhen` | License | Upstream URL |
| :--- | :--- | :--- | :--- |
| **SeedVR2** (`numz/ComfyUI-SeedVR2_VideoUpscaler`, ByteDance SeedVR2) | Optional 3B/7B 1-step diffusion backbone paired with `Yiyan-OmniDualSkip v2.4` | **Apache-2.0** | https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler |
| **VOSR 2.0** (`cswry/VOSR`, `CSWRY/VOSR`) | Vision-only 1.4B one-step DiT backbone for text/UI/document/photo restoration | **Apache-2.0** | https://github.com/cswry/VOSR |
| **RapidOCR** (`rapidocr-onnxruntime`) | Fast ONNX OCR engine for SoftRef guidance and Anti-Goodhart CER benchmarking | **Apache-2.0** | https://github.com/RapidAI/RapidOCR |
| **Baidu PaddleOCR / PP-OCRv5** (`PaddlePaddle/PaddleOCR`, `frotms/PaddleOCR2Pytorch`, `JoyCN/PaddleOCR-Pytorch`, `bluecopa/paddleocr-v5-onnx`) | Frozen differentiable `PP-OCRv5_server_rec` stroke+CTC training teacher for `OmniLoRA v3` & optional ONNX `SoftRef` backend (18,385-class CJK/Digit/Formula) | **Apache-2.0** | https://github.com/PaddlePaddle/PaddleOCR |
| **PaddleOCR-VL** (`PaddlePaddle/PaddleOCR-VL`) | Optional 0.9B VLM text spotter for tiny/dense CJK & Latin typography | **Apache-2.0** | https://huggingface.co/PaddlePaddle |
| **Real-ESRGAN** (`RealESRGAN_x4plus`, `RealESRGAN_x4plus_anime_6B`) | Classic photography (severe noise/Row-4) and fast anime 6B upscaling backbones | **BSD-3-Clause** | https://github.com/xinntao/Real-ESRGAN |
| **PLKSR** (`dslisleedh/PLKSR`) | Architectural inspiration for Partial Large Kernel CNN acceleration | **MIT** | https://github.com/dslisleedh/PLKSR |
| **4xNomosWebPhoto_RealPLKSR** (Philip Hofmann / `Phips`) | Fast real-world photography RealPLKSR weights (loaded via `spandrel`) | **CC-BY-4.0** (attribution required) | https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR |
| **4xNomos8kDAT** (Philip Hofmann / `Phips`) | DAT Vision Transformer weights (optional benchmark/backbone via `spandrel`) | **CC-BY-4.0** (attribution required) | https://huggingface.co/Phips/4xNomos8kDAT |
| **FlashVSR / FlashVSR+** (`OpenImagingLab/FlashVSR_Plus`) | Architectural inspiration for lightweight conditional decoding (`TCDecoder`) | **Apache-2.0** | https://github.com/OpenImagingLab/FlashVSR_Plus |
| **Kandinsky ImageSR 2.0** (`kandinskylab/kandinsky-image-sr`) | Inspiration for boundary-aware Hanning window seamless tiling | **MIT** | https://github.com/kandinskylab/kandinsky-image-sr |
| **Spandrel** (`chaiNNer-org/spandrel`) | Unified PyTorch SR architecture loader | **MIT** | https://github.com/chaiNNer-org/spandrel |
| **PyTorch / Pillow / NumPy** | Core runtime dependencies | BSD-3 / HPND | https://pytorch.org |

> **Important Note on Commercial Use:** Users who enable optional third-party weights (such as `CC-BY-4.0` weights by Philip Hofmann or `VOSR 2.0` upstream checkpoints) must comply with those upstream attribution and model-card terms. The core mathematical shield (`shield.py`), Bayesian OCR sharpening (`soft_ref.py`), seamless tiling (`tiling.py`), Lean 4 invariants (`lean/`), ComfyUI nodes (`comfyui_node/`), and benchmark suite (`ocr_bench.py`) are 100% pure Apache-2.0.
