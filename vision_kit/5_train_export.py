#!/usr/bin/env python3
"""Fine-tune YOLO11n lalu export ONNX untuk node C++ (vision1/vision2).
Bobot awal yolo11n.pt harus sudah ada di laptop SEBELUM berangkat (di lokasi mungkin tanpa internet).

  python3 5_train_export.py --data ~/kki_data/dataset/data.yaml --name lomba_v1
"""
import argparse, shutil
from pathlib import Path
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="yolo11n.pt", help="bobot awal (atau best.pt ronde sebelumnya)")
    ap.add_argument("--name", default="lomba_v1")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.002, help="lr awal AdamW; turunkan (mis. 0.001) saat lanjut dari model latihan")
    ap.add_argument("--optimizer", default="AdamW", help="harus eksplisit: 'auto' mengabaikan lr0 pada training pendek")
    ap.add_argument("--device", default="0")
    ap.add_argument("--export-imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"),
                    help="harus sama dengan input_height/input_width node C++")
    ap.add_argument("--model-dir", default="~/kki_model")
    a = ap.parse_args()

    model = YOLO(a.weights)
    # hsv_h dikecilkan: warna adalah identitas kelas, jangan digeser jauh oleh augmentasi
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, lr0=a.lr0, optimizer=a.optimizer,
                project="runs", name=a.name, exist_ok=True, patience=30,
                hsv_h=0.01, hsv_s=0.6, hsv_v=0.4, fliplr=0.5, close_mosaic=10)
    best = Path("runs") / a.name / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=a.data, device=a.device)
    print(f"\nmAP50 val = {metrics.box.map50:.3f} | mAP50-95 = {metrics.box.map:.3f}")

    onnx = None
    for opset in (12, 13, 17):   # opset 12 = yang dipakai di CARA_PAKAI.md; fallback kalau gagal
        try:
            onnx = YOLO(str(best)).export(format="onnx", imgsz=a.export_imgsz, opset=opset,
                                          simplify=False, dynamic=False)
            print(f"Export ONNX OK (opset {opset})"); break
        except Exception as e:
            print(f"Export opset {opset} gagal: {e}")
    if onnx is None: raise SystemExit("Export ONNX gagal semua opset.")

    try:   # onnxruntime di mini PC menolak ir_version > 9 (lihat CARA_PAKAI.md) -> turunkan
        import onnx as onnx_lib   # jangan beri nama 'onnx': itu variabel path
        m = onnx_lib.load(onnx); m.ir_version = min(m.ir_version, 9); onnx_lib.save(m, onnx)
    except ImportError:
        print("PERINGATAN: paket onnx belum terpasang, ir_version TIDAK dipatch (pip install onnx)")

    try:   # cek bentuk output = [1, 4+jumlah_kelas, N] seperti yang diharapkan decoder C++
        import numpy as np, onnxruntime as ort
        s = ort.InferenceSession(onnx)
        shp = s.run(None, {s.get_inputs()[0].name: np.zeros((1, 3, *a.export_imgsz), "float32")})[0].shape
        print("Output ONNX:", shp, "-> kanal =", shp[1], "(harus 4 + jumlah kelas)")
    except ImportError:
        print("onnxruntime belum terpasang, cek bentuk output dilewati.")

    dst = Path(a.model_dir).expanduser(); dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, dst / f"{a.name}.pt"); shutil.copy(onnx, dst / f"{a.name}.onnx")
    print(f"Disalin ke {dst}/{a.name}.pt dan .onnx")


if __name__ == "__main__":
    main()
