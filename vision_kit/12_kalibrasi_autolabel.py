#!/usr/bin/env python3
"""Ukur seberapa bisa model dipercaya sebagai pelabel, memakai LABEL TANGANMU sebagai kunci jawaban.
Hasilnya autolabel_thresholds.json (ambang skor per kelas) yang dibaca 6_autolabel_model.py.

Pakai gambar VAL hasil 4_split.py (model belum pernah melihatnya saat latihan), jadi angkanya jujur.

  python3 12_kalibrasi_autolabel.py --weights runs/latihan_v0/weights/best.pt \\
      --data ~/KKI_PROYEK/kki_data/dataset
  # tambahan: cari label tanganmu yang kemungkinan SALAH (model yakin tapi beda dengan label)
  python3 12_kalibrasi_autolabel.py --weights runs/latihan_v0/weights/best.pt \\
      --data ~/KKI_PROYEK/kki_data/dataset --audit --raw-node ~/KKI_PROYEK/kki_data/raw_node

Yang ditampilkan:
  - per kelas: jumlah label tangan di val, precision & recall pada ambang terpilih
  - tabel tertukar kelas (label tangan X, model bilang Y)
  - kelas yang terlalu sedikit sampelnya -> ambang dibuat ketat (0.90), jangan percaya auto-label kelas itu
"""
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path
import cv2
from kit_common import load_cfg, class_names, list_images
from autolabel_lib import match_dets, draw_tile, to_node_view

GRID = [round(0.05 * k, 2) for k in range(2, 20)]   # 0.10 .. 0.95


def read_gt(lbl):
    out = []
    if lbl.exists():
        for ln in lbl.read_text().splitlines():
            v = ln.split()
            if len(v) >= 5: out.append((int(float(v[0])), *map(float, v[1:5])))
    return out


def pick_threshold(items, target, min_pred=3):
    """items = [(skor, benar?)]. Ambang terendah dengan precision >= target (+0.05 pengaman)."""
    for t in GRID:
        sel = [ok for c, ok in items if c >= t]
        if len(sel) >= min_pred and sum(sel) / len(sel) >= target:
            return min(round(t + 0.05, 2), 0.95)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="folder dataset hasil 4_split.py (berisi images/ dan labels/)")
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--classes", default="classes.yaml")
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--out", default="autolabel_thresholds.json")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--device", default="0")
    ap.add_argument("--audit", action="store_true", help="cari kandidat label tangan yang salah (pakai train+val)")
    ap.add_argument("--audit-top", type=int, default=40)
    ap.add_argument("--raw-node", help="untuk --audit: folder raw_node supaya path asli di raw/ bisa ditampilkan")
    a = ap.parse_args()

    names = class_names(load_cfg(a.classes))
    data = Path(a.data).expanduser()
    splits = ["train", "val"] if (a.audit or a.split == "all") else [a.split]
    imgs = [p for s in splits for p in list_images(data / "images" / s)]
    imgs = [p for p in imgs if not re.search(r"_x\d+$", p.stem)]   # lewati salinan oversample (_x2, _x3)
    cal = {"train", "val"} if a.split == "all" else {a.split}      # split untuk menghitung ambang (audit boleh lebih luas)
    if not imgs: raise SystemExit(f"Tidak ada gambar di {data}/images/{splits}")

    from ultralytics import YOLO
    model = YOLO(a.weights)
    if len(model.names) != len(names):
        raise SystemExit(f"Model punya {len(model.names)} kelas, classes.yaml {len(names)}.")

    per_cls = defaultdict(list)            # cls -> [(skor, tp)]
    n_gt, missed = Counter(), Counter()
    confusion = Counter()                  # (kelas_label, kelas_model) -> jumlah (skor >= 0.25)
    audit = []                             # (tingkat, gambar, alasan, gt, preds)
    for i in range(0, len(imgs), 16):
        batch = imgs[i:i + 16]
        results = model.predict([str(p) for p in batch], conf=0.05, iou=a.iou, agnostic_nms=True,
                                imgsz=a.imgsz, device=a.device, verbose=False)
        for p, r in zip(batch, results):
            gt = read_gt((data / "labels" / p.parent.name / f"{p.stem}.txt"))
            b = r.boxes
            preds = [(int(c), float(s), *xywh) for c, s, xywh in zip(b.cls.tolist(), b.conf.tolist(), b.xywhn.tolist())]
            res, miss = match_dets(gt, preds)
            if p.parent.name in cal:
                for g in gt: n_gt[g[0]] += 1
                for i_p, (tp, _, tertukar) in res.items():
                    per_cls[preds[i_p][0]].append((preds[i_p][1], tp))
                    if not tp and tertukar is not None and preds[i_p][1] >= 0.25:
                        confusion[(tertukar, preds[i_p][0])] += 1
                for j in miss:
                    if not any(pp[1] >= 0.25 and pp[0] == gt[j][0] for pp in preds): missed[gt[j][0]] += 1
            if a.audit:
                for i_p, (tp, _, tertukar) in res.items():
                    c, conf = preds[i_p][0], preds[i_p][1]
                    if tp or conf < 0.60: continue
                    why = (f"label tangan '{names[tertukar]}', model yakin '{names[c]}' ({conf:.2f})" if tertukar is not None
                           else f"model yakin ada '{names[c]}' ({conf:.2f}) tapi TIDAK ada di label")
                    audit.append((conf, p, why, gt, preds))
                for j in miss:
                    g = gt[j]
                    if not any(pp[1] >= 0.25 and pp[0] == g[0] for pp in preds):
                        audit.append((0.5, p, f"label tangan '{names[g[0]]}' tidak dikenali model sama sekali (kotak terlalu longgar/salah kelas/objek tidak ada?)", gt, preds))

    print(f"\nAmbang dihitung dari split: {'+'.join(sorted(cal))} ({sum(1 for p in imgs if p.parent.name in cal)} gambar)")
    thr = {"_default": 0.60, "_lo": 0.25}
    print(f"{'kelas':8} {'GT':>4} {'ambang':>7} {'precision':>10} {'recall':>7}   catatan")
    for c, n in enumerate(names):
        items = per_cls[c]
        t = pick_threshold(items, a.target_precision)
        note = ""
        if n_gt[c] < 10: note = f"HANYA {n_gt[c]} label tangan di split ini -> angka tidak bisa dipercaya"
        if t is None or n_gt[c] < 10:
            t = 0.90
            note = (note + "; " if note else "") + "ambang dikunci 0.90: semua tebakan kelas ini WAJIB dicek"
        sel = [ok for s, ok in items if s >= t]
        prec = sum(sel) / len(sel) if sel else float("nan")
        rec = sum(sel) / n_gt[c] if n_gt[c] else float("nan")
        thr[n] = t
        print(f"{n:8} {n_gt[c]:>4} {t:>7.2f} {prec:>10.2f} {rec:>7.2f}   {note}")
    if confusion:
        print("\nTertukar kelas (label tangan -> model):")
        for (g, pr), k in confusion.most_common(): print(f"  {names[g]} -> {names[pr]}: {k}x")
    if sum(missed.values()):
        print("Label tangan yang tidak ditemukan model sama sekali:", {names[c]: k for c, k in missed.items()})
    Path(a.out).expanduser().write_text(json.dumps(thr, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAmbang disimpan ke {a.out} (dibaca otomatis oleh 6_autolabel_model.py kalau dijalankan dari folder ini)")

    if a.audit:
        audit.sort(key=lambda x: -x[0])
        seen, lines, tiles = set(), [], []
        mapping = {}
        if a.raw_node:
            rn = Path(a.raw_node).expanduser()
            mapping = {"_".join(q.relative_to(rn).with_suffix("").parts): q for q in list_images(rn)}
        for conf, p, why, gt, preds in audit:
            key = (p, why)
            if key in seen: continue
            seen.add(key)
            asli = mapping.get(p.stem)
            asli = str(Path(*[x if x != "raw_node" else "raw" for x in asli.parts])) if asli else str(p)
            lines.append(f"{asli} | {why}")
            if len(tiles) < a.audit_top:
                tiles.append(draw_tile(cv2.imread(str(p)), [x for x in preds if x[1] >= 0.25], names,
                                       len(tiles) + 1, p.stem, "cek", gt=gt))
        out = Path("audit_label.txt"); out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        from autolabel_lib import make_montages
        pdir = Path("audit_preview"); pdir.mkdir(exist_ok=True)
        for m, mont in enumerate(make_montages(tiles), 1): cv2.imwrite(str(pdir / f"audit_{m:02d}.jpg"), mont)
        print(f"\nAUDIT: {len(lines)} kandidat label bermasalah -> {out} dan montase {pdir}/ (kotak PUTIH = label tanganmu, berwarna = tebakan model)")
        print("Bukan berarti pasti salah: bisa label tangan keliru, bisa juga model yang keliru. Periksa mata, perbaiki di LabelImg kalau memang salah.")


if __name__ == "__main__":
    main()
