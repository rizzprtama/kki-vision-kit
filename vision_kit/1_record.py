#!/usr/bin/env python3
"""Perekam frame dari kamera kapal (jalan di mini PC, TANPA ROS).
Simpan frame resolusi penuh, otomatis buang frame blur & frame kembar.

Contoh:
  python3 1_record.py --cams 0 1 --tag lokasi_pagi --interval 0.5 --fourcc MJPG
  python3 1_record.py --cams rekaman_hp.mp4 --tag hp        # ekstrak frame dari video
STOP node vision dulu (kamera tidak bisa dipakai dua program sekaligus).
"""
import argparse, time
from datetime import datetime
from pathlib import Path
import cv2, numpy as np


def open_src(src, w, h, fourcc):
    is_file = not src.isdigit()
    cap = cv2.VideoCapture(src if is_file else int(src))
    if not cap.isOpened():
        raise SystemExit(f"Gagal buka sumber: {src}")
    if not is_file:
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if w: cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        if h: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap, is_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", default=["0"], help="index kamera atau path video")
    ap.add_argument("--out", default="~/kki_data/raw")
    ap.add_argument("--tag", default="sesi", help="nama sesi, mis. lokasi_pagi / mendung")
    ap.add_argument("--interval", type=float, default=0.5, help="detik antar simpan")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fourcc", default="", help="mis. MJPG")
    ap.add_argument("--blur-ratio", type=float, default=0.4,
                    help="buang frame yang ketajamannya < rasio x median frame terakhir (0 = nonaktif)")
    ap.add_argument("--dup-thr", type=float, default=1.5, help="selisih rata-rata minimum vs frame tersimpan terakhir (0 = nonaktif)")
    ap.add_argument("--max", type=int, default=0, help="berhenti setelah N frame/kamera (0 = tanpa batas)")
    ap.add_argument("--show", action="store_true", help="tampilkan preview (tekan q untuk stop)")
    a = ap.parse_args()

    session = Path(a.out).expanduser() / f"{a.tag}_{datetime.now():%Y%m%d_%H%M%S}"
    cams = []  # (label, cap, is_file, folder)
    for i, s in enumerate(a.cams):
        cap, is_file = open_src(s, a.width, a.height, a.fourcc)
        label = f"cam{s}" if not is_file else f"vid{i}"
        folder = session / label
        folder.mkdir(parents=True, exist_ok=True)
        print(f"[{label}] {int(cap.get(3))}x{int(cap.get(4))} -> {folder}")
        cams.append({"label": label, "cap": cap, "file": is_file, "dir": folder,
                     "n": 0, "blur": 0, "dup": 0, "last": None, "sharp": []})

    first = cams[0]
    last_t, last_print, t0 = -1e9, time.time(), time.time()
    try:
        while True:
            frames = []
            for c in cams:
                ok, f = c["cap"].read()
                frames.append(f if ok else None)
            if all(f is None for f in frames):
                break
            t = first["cap"].get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if first["file"] else time.time()
            if a.show:
                for c, f in zip(cams, frames):
                    if f is not None: cv2.imshow(c["label"], f)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
            if t - last_t < a.interval:
                continue
            last_t = t
            for c, f in zip(cams, frames):
                if f is None: continue
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                hist = c["sharp"]
                blurry = a.blur_ratio > 0 and len(hist) >= 5 and sharp < a.blur_ratio * float(np.median(hist))
                hist.append(sharp); del hist[:-30]
                if blurry:
                    c["blur"] += 1; continue
                small = cv2.resize(gray, (64, 36)).astype(np.float32)
                if a.dup_thr > 0 and c["last"] is not None and np.abs(small - c["last"]).mean() < a.dup_thr:
                    c["dup"] += 1; continue
                c["last"] = small
                c["n"] += 1
                cv2.imwrite(str(c["dir"] / f"{c['label']}_{c['n']:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if time.time() - last_print > 5:
                last_print = time.time()
                print(" | ".join(f"{c['label']}: {c['n']} simpan, {c['blur']} blur, {c['dup']} kembar" for c in cams))
            if a.max and all(c["n"] >= a.max for c in cams): break
    except KeyboardInterrupt:
        pass
    finally:
        for c in cams: c["cap"].release()
        cv2.destroyAllWindows()
    print(f"\nSelesai ({time.time()-t0:.0f}s). Folder: {session}")
    for c in cams:
        print(f"  {c['label']}: {c['n']} frame (buang {c['blur']} blur, {c['dup']} kembar)")


if __name__ == "__main__":
    main()
