#!/usr/bin/env python3
"""Antrean review: model memprediksi, lalu HANYA gambar yang mencurigakan ditampilkan ke manusia.
Dua mode:
  1) antrean (jalankan di folder rekaman BERURUTAN penuh, bukan subset hasil 7_select_diverse; pool TIDAK diubah):
     python3 10_review_queue.py --weights runs/latihan_v1/weights/best.pt --images ~/kki_data/pool \
         --out ~/kki_data/raw/ronde1 --qa-out ~/kki_data/qa1 --budget 3000
     -> --out   : gambar mencurigakan + label prediksi (.txt), koreksi di LabelImg, lalu masuk 4_split
        --qa-out: 5% acak dari gambar yang lolos + label prediksi; JANGAN masuk 4_split (hanya untuk dinilai)
  2) laporan QA: setelah manusia mengecek qa_list.txt, tulis qa_result.txt berisi baris "path,ok" atau "path,salah"
     python3 10_review_queue.py --report qa_result.txt
Tanda mencurigakan: skor rendah | kotak 'yatim' (tidak ada kotak dekat di frame sebelum & sesudah) |
kelas berganti pada objek yang sama | frame kosong di antara dua frame berisi.
Frame diurutkan per folder lewat nama file (1_record.py memberi nomor urut).
"""
import argparse, math, random, shutil
from collections import defaultdict
from pathlib import Path
from kit_common import list_images, reviewed_rel


def flags(seq, low=0.5, near=0.12):
    """seq = daftar per-frame [(cls, conf, cx, cy)] (cx, cy ternormalisasi). Hasil: daftar set tanda per frame."""
    close = lambda a, b: math.hypot(a[2] - b[2], a[3] - b[3]) < near
    out = []
    for t, dets in enumerate(seq):
        prev = seq[t - 1] if t > 0 else None
        nxt = seq[t + 1] if t + 1 < len(seq) else None
        f = set()
        if any(d[1] < low for d in dets): f.add("skor_rendah")
        for d in dets:
            mp = [e for e in prev if close(d, e)] if prev is not None else None
            mn = [e for e in nxt if close(d, e)] if nxt is not None else None
            if (mp is not None or mn is not None) and not mp and not mn: f.add("yatim")
            if any(e[0] != d[0] for e in (mp or []) + (mn or [])): f.add("kelas_berganti")
        if not dets and prev and nxt: f.add("kosong_di_tengah")
        out.append(f)
    return out


def export(items, root, dst, names):
    """salin gambar + tulis label prediksi (items = [(path, isi_label)]) ke dst, struktur folder sama dengan root."""
    from kit_common import write_classes_txt
    for p, lines in items:
        o = dst / p.relative_to(root)
        o.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, o); o.with_suffix(".txt").write_text(lines)
        write_classes_txt(o.parent, names)


def wilson(bad, n, z=1.96):
    """interval kepercayaan 95% untuk proporsi label salah."""
    if n == 0: return 0.0, 1.0
    p = bad / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def report(path):
    rows = [l.rsplit(",", 1) for l in Path(path).read_text().splitlines() if "," in l]
    bad = sum(1 for _, v in rows if v.strip().lower() == "salah")
    lo, hi = wilson(bad, len(rows))
    print(f"QA: {len(rows)} gambar dicek, {bad} salah -> label salah {bad/max(len(rows),1):.1%} (95%: {lo:.1%} - {hi:.1%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights"); ap.add_argument("--images")
    ap.add_argument("--out"); ap.add_argument("--qa-out")
    ap.add_argument("--exclude", default="~/kki_data/raw", help="lewati gambar yang sudah ada di folder raw ini (sudah pernah direview)")
    ap.add_argument("--report", help="file qa_result.txt -> hitung estimasi tingkat label salah")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--low", type=float, default=0.5, help="skor di bawah ini = mencurigakan")
    ap.add_argument("--budget", type=int, default=3000, help="maks gambar di review_queue.txt")
    ap.add_argument("--qa", type=float, default=0.05, help="porsi acak dari gambar yang LOLOS, untuk estimasi kualitas")
    ap.add_argument("--device", default="0"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.report: return report(a.report)
    if not (a.weights and a.images and a.out and a.qa_out): ap.error("butuh --weights --images --out --qa-out (atau --report)")

    from ultralytics import YOLO
    model = YOLO(a.weights)
    root = Path(a.images).expanduser()
    by_folder = defaultdict(list)
    for p in list_images(root):
        if "preview" not in p.parts: by_folder[p.parent].append(p)
    names = [model.names[i] for i in sorted(model.names)]
    done = reviewed_rel(a.exclude)   # model tetap jalan di urutan LENGKAP (cek konsistensi butuh tetangga), yang sudah direview dibuang di akhir
    scored, passed = [], []   # scored: (jumlah_tanda, 1-skor_min, path, label); passed: (path, label)
    for folder, ps in sorted(by_folder.items()):
        seq, lines = [], []
        for r in model.predict([str(p) for p in ps], conf=a.conf, device=a.device, stream=True, verbose=False):
            seq.append([(int(c), float(s), x, y) for c, s, (x, y, _, _) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn.tolist())])
            lines.append("".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())))
        for p, d, f, ln in zip(ps, seq, flags(seq, a.low), lines):
            if p.relative_to(root) in done: continue
            if f: scored.append((len(f), 1 - min((x[1] for x in d), default=0.0), p, ln))
            else: passed.append((p, ln))
    scored.sort(key=lambda s: (-s[0], -s[1]))
    random.Random(a.seed).shuffle(passed)
    qa = passed[:max(1, round(len(passed) * a.qa))] if passed else []
    export([(p, ln) for _, _, p, ln in scored[:a.budget]], root, Path(a.out).expanduser(), names)
    qa_dir = Path(a.qa_out).expanduser()
    export(qa, root, qa_dir, names)
    (qa_dir / "qa_list.txt").write_text("\n".join(str(qa_dir / p.relative_to(root)) for p, _ in qa) + "\n")
    print(f"Mencurigakan: {len(scored)} (diekspor sesuai budget: {min(len(scored), a.budget)}) | lolos: {len(passed)} | QA acak: {len(qa)}")


if __name__ == "__main__":
    main()
