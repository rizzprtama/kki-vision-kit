#!/usr/bin/env python3
"""Gandakan gambar LOMBA di folder train hasil 4_split.py (hanya train, val jangan disentuh).
Pakai salinan fisik (_x2, _x3), bukan baris duplikat di daftar, supaya pasti terbaca ultralytics.
Nama file hasil 4_split diawali nama folder sesi, jadi sesi lomba dikenali lewat --prefix (sama dgn --tag 1_record).

  python3 11_oversample.py --dataset ~/kki_data/dataset --prefix lomba --times 3
"""
import argparse, re, shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--prefix", required=True, help="awalan nama file sesi lomba, mis. lomba")
    ap.add_argument("--times", type=int, default=3, help="total kopi per gambar (3 = asli + 2 salinan)")
    a = ap.parse_args()

    d = Path(a.dataset).expanduser()
    imgs = [p for p in (d / "images" / "train").iterdir()
            if p.name.startswith(a.prefix) and not re.search(r"_x\d+$", p.stem)]
    if not imgs: raise SystemExit(f"Tidak ada gambar train berawalan '{a.prefix}' di {d/'images'/'train'}")
    for p in imgs:
        lbl = d / "labels" / "train" / f"{p.stem}.txt"
        for k in range(2, a.times + 1):
            shutil.copy(p, p.with_name(f"{p.stem}_x{k}{p.suffix}"))
            shutil.copy(lbl, lbl.with_name(f"{p.stem}_x{k}.txt"))
    total = len(list((d / "images" / "train").iterdir()))
    print(f"{len(imgs)} gambar lomba x{a.times} -> total train sekarang {total}")


if __name__ == "__main__":
    main()
