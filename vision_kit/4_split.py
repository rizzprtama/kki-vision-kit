#!/usr/bin/env python3
"""Bagi dataset train/val -> struktur YOLO + data.yaml.
Split per BLOK frame berurutan (bukan acak per frame), karena frame berdekatan hampir
kembar; kalau diacak, val 'bocor' dan mAP terlihat bagus padahal menipu.

  python3 4_split.py --raw ~/kki_data/raw --out ~/kki_data/dataset
"""
import argparse, random, shutil
from collections import defaultdict
from pathlib import Path
import yaml
from kit_common import load_cfg, class_names, list_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="~/kki_data/dataset")
    ap.add_argument("--classes", default="classes.yaml")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--block", type=int, default=30, help="jumlah frame berurutan per blok")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    raw, out = Path(a.raw).expanduser(), Path(a.out).expanduser()
    names = class_names(load_cfg(a.classes))
    folders, unlabeled = defaultdict(list), 0
    for p in list_images(raw):
        if "preview" in p.parts: continue
        if not p.with_suffix(".txt").exists(): unlabeled += 1; continue
        folders[p.parent].append(p)
    blocks = []
    for f, ps in folders.items():
        ps.sort()
        blocks += [ps[i:i + a.block] for i in range(0, len(ps), a.block)]
    if len(blocks) < 2: raise SystemExit("Butuh minimal 2 blok berlabel (rekam lebih banyak).")
    random.Random(a.seed).shuffle(blocks)
    n_val = max(1, round(len(blocks) * a.val))
    split = {"val": blocks[:n_val], "train": blocks[n_val:]}

    if out.exists(): shutil.rmtree(out)
    count = {}
    for name, bl in split.items():
        (out / "images" / name).mkdir(parents=True); (out / "labels" / name).mkdir(parents=True)
        count[name] = 0
        for b in bl:
            for p in b:
                stem = "_".join(p.relative_to(raw).with_suffix("").parts)
                shutil.copy(p, out / "images" / name / f"{stem}{p.suffix}")
                shutil.copy(p.with_suffix(".txt"), out / "labels" / name / f"{stem}.txt")
                count[name] += 1
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
                        "names": dict(enumerate(names))}, f, allow_unicode=True, sort_keys=False)
    print(f"train: {count['train']} gambar, val: {count['val']} gambar "
          f"(gambar tanpa file label dilewati: {unlabeled})")
    print(f"data.yaml: {out/'data.yaml'}")


if __name__ == "__main__":
    main()
