#!/usr/bin/env python3
"""Buat salinan dataset 'versi node': gambar diperkecil ke 432x240 lalu dikembalikan ke 640x360,
persis seperti yang dilihat model di kapal (pre_resize node C++). Label .txt disalin apa adanya
(koordinat ternormalisasi tidak berubah). Latih dari salinan ini, bukan dari rekaman asli.

  python3 9_node_view.py --src ~/kki_data/raw --dst ~/kki_data/raw_node
"""
import argparse, shutil
from pathlib import Path
import cv2
from kit_common import list_images
from autolabel_lib import UNREVIEWED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 360], metavar=("W", "H"), help="= frame_width/height node")
    ap.add_argument("--pre", type=int, nargs=2, default=[432, 240], metavar=("W", "H"), help="= pre_resize_width/height node")
    a = ap.parse_args()

    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    n, skipped = 0, set()
    for p in list_images(src):
        if "preview" in p.parts: continue
        rel = p.relative_to(src)
        blok = next((src.joinpath(*rel.parts[:i]) for i in range(len(rel.parts))
                     if (src.joinpath(*rel.parts[:i]) / UNREVIEWED).exists()), None)
        if blok is not None:   # label tebakan auto-label yang belum disetujui: jangan masuk training
            skipped.add(blok); continue
        img = cv2.imread(str(p))
        if img is None: continue
        img = cv2.resize(img, tuple(a.size), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(img, tuple(a.pre), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(img, tuple(a.size), interpolation=cv2.INTER_LINEAR)
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        for ext in (".txt",):
            if p.with_suffix(ext).exists(): shutil.copy(p.with_suffix(ext), out.with_suffix(ext))
        if (p.parent / "classes.txt").exists(): shutil.copy(p.parent / "classes.txt", out.parent / "classes.txt")
        n += 1
    print(f"{n} gambar -> {dst}")
    for b in sorted(skipped):
        print(f"DILEWATI (belum disetujui): {b}  -> periksa lalu: python3 6_autolabel_model.py --approve {b}")


if __name__ == "__main__":
    main()
