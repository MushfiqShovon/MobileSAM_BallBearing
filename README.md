# Running the pipeline on the Qualcomm Dragonwing IQ-9075 NPU

This folder deploys the YOLOv8 → SAM defect-segmentation pipeline to the IQ-9075's
**Hexagon NPU (HTP, hexagon v73 / QCS9075)**. All heavy compute runs on the NPU;
only pre/post-processing (resize, NMS, prompt building, overlay) runs on the CPU.

Because SAM 1.0 `vit_h` (637M-param encoder) is far too large for an NPU, the
on-device pipeline swaps it for **MobileSAM** (TinyViT 5M encoder, near-identical
mask quality). The YOLO→box→mask logic is unchanged: each YOLO box becomes a
2-point SAM prompt (top-left corner label 2, bottom-right corner label 3).

```
image ─► YOLOv8 W8A16 (HTP) ─► boxes ─► corners as prompts
                                        └► MobileSAM encoder FP16 (HTP)
                                        └► MobileSAM decoder FP16 (HTP) ─► masks
```

## Model artifacts (place in `iq9075/models/`, not stored in git)

Compiled with Qualcomm AI Hub for the `Dragonwing IQ-9075 EVK`
(`--target_runtime precompiled_qnn_onnx` = ONNX wrapping an HTP context binary):

| File | Model | Precision |
| --- | --- | --- |
| `yolov8s_iq9075_w8a16_epctx.onnx` (+ `.bin`) | trained YOLOv8s detector | W8A16 (INT8 weights / INT16 act.) |
| `mobilesam_encoder_iq9075_epctx.onnx` (+ `.bin`) | MobileSAM image encoder | FP16 |
| `mobilesam_decoder_iq9075_epctx.onnx` (+ `.bin`) | MobileSAM mask decoder (2-point/box mode) | FP16 |

To regenerate: see `../README.md` + AI Hub docs — quantize job (100 calibration
images) → compile job with `--target_runtime precompiled_qnn_onnx --quantize_io`,
device `Dragonwing IQ-9075 EVK`. MobileSAM:
`qai-hub-models export mobilesam --runtime precompiled_qnn_onnx --precision float
--num-of-points 2 --device "Dragonwing IQ-9075 EVK"`.

## Board setup (Qualcomm Ubuntu, aarch64)

```bash
# 1. python deps (QNN EP wheel bundles the QAIRT runtime libraries)
python3 -m venv ~/npu-env && source ~/npu-env/bin/activate
pip install onnxruntime-qnn opencv-python-headless numpy

# 2. copy this folder + models + a few test images from your dev machine
#    (run on the dev machine)
scp -r iq9075 samples <user>@<board-ip>:~/bearing/
scp iq9075-models/*.onnx iq9075-models/*.bin <user>@<board-ip>:~/bearing/iq9075/models/
```

## Run

```bash
source ~/npu-env/bin/activate
cd ~/bearing/iq9075
python3 run_pipeline_npu.py --source ../samples --out runs/npu_out
```

Each session prints its execution providers — confirm `QNNExecutionProvider`
is listed first (that means the graph is on the HTP). `--cpu` forces CPU for
debugging/accuracy comparison. Output images have per-class colored masks:
red = aocao (groove), yellow = cashang (scratch), blue = huahen (scratch-mark).

## Precision notes

- The IQ-9075 HTP supports FP16 natively (`htp-supports-fp16:true`); FP32 is never
  supported on HTP. The NPU's 100 TOPS rating is the INT8 rate — hence the W8A16
  YOLO build. MobileSAM ships FP16 (only precision offered by qai-hub-models for it).
- If quantized YOLO accuracy drops on the subtle `huahen` class, compare against
  the FP16 YOLO build (`yolov8s_iq9075_htp.bin`) and consider more calibration data.

## Troubleshooting

- **QNNExecutionProvider missing / falls back to CPU** — check `libQnnHtp.so` is
  reachable: the onnxruntime-qnn wheel bundles it; otherwise point
  `backend_path` in `run_pipeline_npu.py` at the QAIRT install
  (e.g. `/opt/qcom/aistack/qairt/<version>/lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so`).
- **Context binary rejected / version error** — the `.bin` is SoC-specific
  (QCS9075, hexagon v73, soc id 77) AND QAIRT-version-sensitive: these artifacts
  were compiled with **QAIRT 2.45** on AI Hub. The onnxruntime-qnn pip wheel
  bundles its own recent QAIRT, so prefer its bundled libs over the board's
  system QAIRT 2.42. If you must use the system runtime and it rejects the
  binary, recompile on AI Hub pinning the SDK: add
  `--compile-options "--qairt_version 2.42"` (or upgrade the board's QAIRT).
- **Slow first inference** — HTP "warm-up" on first run is normal; time the 2nd+.
