#!/usr/bin/env python3
"""Kalibrasi rentang HSV tiap kelas dari contoh gambar di lokasi.
Tiap kelas: muncul beberapa gambar, gambar kotak DI DALAM objek (jangan kena air/tepi),
ENTER = ambil, c = lewati gambar itu. Hasil ditulis ke classes.yaml (backup .bak dibuat).

  python3 2_calibrate_hsv.py --images ~/kki_data/raw
"""
import argparse, random, shutil
import cv2, numpy as np, yaml
from kit_common import load_cfg, list_images


def ranges_from_pixels(px):
    """px: Nx3 uint8 (HSV). Return list rentang [[lo],[hi]]. Hue merah (wrap 179->0) dipecah jadi 2."""
    H, S, V = (px[:, i].astype(int) for i in range(3))
    wrap = (H < 20).mean() > 0.1 and (H > 160).mean() > 0.1
    if wrap:
        H = (H + 90) % 180
    h_lo, h_hi = np.percentile(H, [3, 97])
    s_lo = max(int(np.percentile(S, 3)) - 25, 30)
    v_lo = max(int(np.percentile(V, 3)) - 25, 30)
    h_lo, h_hi = int(h_lo) - 6, int(h_hi) + 6
    if not wrap:
        return [[[max(h_lo, 0), s_lo, v_lo], [min(h_hi, 179), 255, 255]]]
    a, b = (h_lo - 90) % 180, (h_hi - 90) % 180   # balik ke hue asli
    return [[[a, s_lo, v_lo], [179, 255, 255]], [[0, s_lo, v_lo], [b, 255, 255]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--classes", default="classes.yaml")
    ap.add_argument("--n", type=int, default=8, help="jumlah gambar contoh per kelas")
    a = ap.parse_args()

    cfg = load_cfg(a.classes)
    imgs = list_images(a.images)
    if not imgs: raise SystemExit("Tidak ada gambar.")
    for cls in cfg["classes"]:
        px = []
        for p in random.sample(imgs, min(a.n, len(imgs))):
            img = cv2.imread(str(p))
            x, y, w, h = cv2.selectROI(f"[{cls['name']}] kotak DI DALAM objek, ENTER=ok, c=lewati", img, False)
            cv2.destroyAllWindows()
            if w < 3 or h < 3: continue
            hsv = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2HSV).reshape(-1, 3)
            px.append(hsv[(hsv[:, 1] >= 40) & (hsv[:, 2] >= 40)])  # buang pantulan putih/gelap
        px = [q for q in px if len(q)]
        if not px:
            print(f"{cls['name']}: tidak ada sampel, rentang lama dipertahankan"); continue
        cls["ranges"] = ranges_from_pixels(np.vstack(px))
        print(f"{cls['name']}: {cls['ranges']}")
    shutil.copy(a.classes, a.classes + ".bak")
    with open(a.classes, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=None)
    print(f"Disimpan ke {a.classes} (backup: {a.classes}.bak)")


if __name__ == "__main__":
    main()
