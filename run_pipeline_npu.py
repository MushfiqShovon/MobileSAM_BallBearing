"""Ball-bearing defect segmentation on the Qualcomm IQ-9075 NPU (Hexagon HTP).

Pipeline (all heavy compute on the NPU via ONNX Runtime QNN EP):
    image -> YOLOv8 (W8A16, HTP) -> defect boxes -> box corners as SAM prompts
          -> MobileSAM encoder (FP16, HTP) -> MobileSAM decoder (FP16, HTP) -> masks

Models are AI-Hub-compiled `precompiled_qnn_onnx` artifacts (ONNX wrapping a QNN
HTP context binary for QCS9075 / hexagon v73). Load them with onnxruntime-qnn.

Usage (on the board):
    python3 run_pipeline_npu.py --source samples/ --out runs/npu_out
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

# onnxruntime-qnn (>=1.24) ships the QNN EP as a *plugin* library that must be
# registered before it appears in get_available_providers(). Older ORT had QNN
# built in; newer ORT (1.27 here) requires this explicit registration.
_QNN_READY = False
try:
    import onnxruntime_qnn  # Qualcomm QNN EP plugin + QAIRT runtime libs
    if hasattr(ort, "register_execution_provider_library"):
        ort.register_execution_provider_library(
            "QNNExecutionProvider", onnxruntime_qnn.get_library_path())
    _QNN_READY = "QNNExecutionProvider" in ort.get_available_providers()
except Exception as e:  # noqa: BLE001
    print(f"  [warn] QNN plugin not registered ({e}); will use CPU EP")

# Each model dir holds the EPContext .onnx plus its model.bin (referenced by
# relative name from inside the .onnx — keep them together, don't rename the .bin).
# YOLO ships FP16 (not INT8): PTQ of the Ultralytics end-to-end graph collapses
# class scores (mixed-range head); FP16 on HTP verified near-lossless on-device.
DEF_YOLO = os.path.join(MODELS, "yolov8s_fp16", "yolov8s_iq9075_fp16_epctx.onnx")
DEF_SAM_ENC = os.path.join(MODELS, "mobilesam", "encoder.onnx")
DEF_SAM_DEC = os.path.join(MODELS, "mobilesam", "decoder.onnx")

CLASS_NAMES = {0: "aocao", 1: "cashang", 2: "huahen"}
CLASS_COLORS = {0: (0, 0, 255), 1: (0, 255, 255), 2: (255, 128, 0)}  # BGR

YOLO_SIZE = 640
SAM_SIZE = 1024


def make_session(path: str, use_npu: bool = True) -> ort.InferenceSession:
    so = ort.SessionOptions()
    if use_npu and _QNN_READY:
        # Plugin-EP selection API (ORT >= 1.22): attach the QNN device to the
        # session with HTP as the backend and burst perf mode.
        qnn_devs = [d for d in ort.get_ep_devices()
                    if d.ep_name == "QNNExecutionProvider"]
        so.add_provider_for_devices(qnn_devs, {
            "backend_path": onnxruntime_qnn.get_qnn_htp_path(),
            "htp_performance_mode": "burst",
        })
        sess = ort.InferenceSession(path, sess_options=so)
    else:
        sess = ort.InferenceSession(
            path, sess_options=so, providers=["CPUExecutionProvider"])
    print(f"  {os.path.basename(path)} -> providers: {sess.get_providers()}")
    return sess


# ---------------- YOLO ----------------
def letterbox(img, size=YOLO_SIZE, pad=114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), pad, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


def yolo_detect(sess, bgr, conf_thres=0.25, iou_thres=0.45):
    """Returns boxes [N,4] xyxy in ORIGINAL image coords, class ids [N], confs [N]."""
    lb, r, dx, dy = letterbox(bgr)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    inp_name = sess.get_inputs()[0].name
    (out,) = sess.run(None, {inp_name: x})          # (1, 4+nc, 8400)
    pred = out[0].T                                  # (8400, 4+nc)
    cls_scores = pred[:, 4:]
    cls_ids = cls_scores.argmax(1)
    confs = cls_scores.max(1)
    keep = confs >= conf_thres
    pred, cls_ids, confs = pred[keep], cls_ids[keep], confs[keep]
    if len(pred) == 0:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    # xywh (letterbox space) -> xyxy (original space)
    xy, wh = pred[:, :2], pred[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dx) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dy) / r
    h, w = bgr.shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
    # NMS (class-aware via coordinate offset); cv2.dnn.NMSBoxes wants [x,y,w,h]
    offset = cls_ids[:, None].astype(np.float32) * 4096.0
    xywh = boxes.copy()
    xywh[:, 2:] = boxes[:, 2:] - boxes[:, :2]        # xyxy -> xywh
    xywh[:, :2] += offset
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), confs.tolist(), conf_thres, iou_thres)
    idx = np.array(idx).reshape(-1)
    return boxes[idx], cls_ids[idx], confs[idx]


# ---------------- MobileSAM ----------------
def sam_preprocess(bgr):
    """Resize longest side to 1024, pad bottom-right. Returns tensor + scale."""
    h, w = bgr.shape[:2]
    r = SAM_SIZE / max(h, w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((SAM_SIZE, SAM_SIZE, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    # NOTE: AI-Hub-compiled MobileSAM is NHWC (channels-last): (1,1024,1024,3)
    x = rgb.astype(np.float32)[None] / 255.0  # [0,1]; normalization is in-model
    return x, r, nh, nw


def sam_segment_box(enc_out, dec_sess, box_xyxy, r, nh, nw, orig_hw):
    """Segment one YOLO box. Box corners -> 2-point prompt (labels 2=TL, 3=BR)."""
    x1, y1, x2, y2 = box_xyxy
    coords = np.array([[[x1 * r, y1 * r], [x2 * r, y2 * r]]], dtype=np.float32)  # 1024-space
    labels = np.array([[2.0, 3.0]], dtype=np.float32)  # SAM box-corner labels
    names = [i.name for i in dec_sess.get_inputs()]
    feed = {names[0]: enc_out, names[1]: coords, names[2]: labels}
    masks, scores = dec_sess.run(None, feed)          # NHWC: (1,256,256,1), (1,1)
    m = masks[0, :, :, 0]
    m = cv2.resize(m, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_LINEAR)
    m = m[:nh, :nw]                                    # remove pad
    H, W = orig_hw
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return m > 0.0, float(scores[0, 0])


# ---------------- overlay ----------------
def overlay_mask(img, mask, color, alpha=0.5):
    colored = np.zeros_like(img)
    colored[mask] = color
    out = img.copy()
    out[mask] = cv2.addWeighted(img, 1 - alpha, colored, alpha, 0)[mask]
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "npu_out"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--yolo", default=DEF_YOLO)
    ap.add_argument("--sam-enc", default=DEF_SAM_ENC)
    ap.add_argument("--sam-dec", default=DEF_SAM_DEC)
    ap.add_argument("--cpu", action="store_true", help="force CPU EP (debug)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print("loading sessions (QNN EP -> HTP)...")
    yolo = make_session(args.yolo, not args.cpu)
    enc = make_session(args.sam_enc, not args.cpu)
    dec = make_session(args.sam_dec, not args.cpu)
    enc_in = enc.get_inputs()[0].name

    # The CPU-side pre/post-processing here (÷255 normalize, float NMS on logits)
    # assumes float32 YOLO IO. If the model was compiled with --quantize_io the
    # tensors are exposed as quantized uint8/uint16 and the QNN context binary holds
    # the (scale, zero_point) needed to convert — those are NOT recoverable here.
    if "float" not in yolo.get_inputs()[0].type:
        raise SystemExit(
            "YOLO model has quantized IO ({} in / {} out) but this script feeds/reads "
            "float32.\nRecompile the YOLO model WITHOUT --quantize_io so it exposes "
            "float32 IO (internal compute stays W8A16), matching the MobileSAM models:\n"
            "  qai-hub ... compile --target_runtime precompiled_qnn_onnx  "
            "(drop --quantize_io)".format(
                yolo.get_inputs()[0].type, yolo.get_outputs()[0].type))

    imgs = (sorted(glob.glob(os.path.join(args.source, "*.jpg")) +
                   glob.glob(os.path.join(args.source, "*.png")))
            if os.path.isdir(args.source) else [args.source])
    if not imgs:
        raise SystemExit(f"no images at {args.source}")

    for path in imgs:
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        name = os.path.basename(path)
        t0 = time.perf_counter()
        boxes, clss, confs = yolo_detect(yolo, bgr, args.conf)
        t1 = time.perf_counter()
        out = bgr.copy()
        counts: dict = {}
        if len(boxes):
            x, r, nh, nw = sam_preprocess(bgr)
            (emb,) = enc.run(None, {enc_in: x})
            for box, c, cf in zip(boxes, clss, confs):
                mask, _ = sam_segment_box(emb, dec, box, r, nh, nw, bgr.shape[:2])
                col = CLASS_COLORS.get(int(c), (0, 255, 0))
                out = overlay_mask(out, mask, col)
                counts[CLASS_NAMES[int(c)]] = counts.get(CLASS_NAMES[int(c)], 0) + 1
            for box, c, cf in zip(boxes, clss, confs):
                col = CLASS_COLORS.get(int(c), (0, 255, 0))
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
                cv2.putText(out, f"{CLASS_NAMES[int(c)]} {cf:.2f}", (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        t2 = time.perf_counter()
        cv2.imwrite(os.path.join(args.out, name), out)
        print(f"{name:>14}: {len(boxes)} defects {counts} | "
              f"yolo {1e3*(t1-t0):.1f} ms, sam {1e3*(t2-t1):.1f} ms")

    print("\nSaved to:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
