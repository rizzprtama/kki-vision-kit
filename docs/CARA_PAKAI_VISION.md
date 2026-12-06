# Vision kit: rekam di lokasi -> auto-label -> koreksi -> YOLO11n -> ONNX

Alur satu putaran (target total di lokasi: beberapa jam, bukan seharian):

```
[kapal, RC manual]  1_record.py  ->  ~/kki_data/raw/<sesi>/cam*/frame.jpg
[laptop]            2_calibrate_hsv.py   (sekali per kondisi cahaya)
                    3_autolabel_hsv.py   -> .txt YOLO + review_list.txt
                    LabelImg             -> koreksi HANYA yang ada di review_list.txt
                    4_split.py -> 5_train_export.py   -> ~/kki_model/lomba_v1.onnx
ronde berikutnya:   rekam lagi -> 6_autolabel_model.py -> koreksi -> train ulang
```

## Alur 2 tahap: area latihan -> lokasi lomba
1. **Area latihan:** jalankan langkah 1-5 dengan `--tag latihan_...` -> model `latihan_v1`. JANGAN hapus folder `raw/` latihan (gambar + label).
2. **Lokasi lomba:** rekam dengan `--tag lomba_...` ke folder `raw/` yang SAMA, auto-label pakai `6_autolabel_model.py --weights runs/latihan_v1/weights/best.pt` (model latihan jadi pelabel; hanya gambar baru yang diproses), koreksi review_list.
3. **Train lanjut dari model latihan, data latihan + lomba digabung:**
```
python3 4_split.py --raw ~/kki_data/raw --out ~/kki_data/dataset
python3 5_train_export.py --data ~/kki_data/dataset/data.yaml --weights runs/latihan_v1/weights/best.pt --lr0 0.002 --epochs 50 --name lomba_v1
```
Data latihan wajib ikut dilatih ulang (bukan cuma data lomba), kalau tidak model lupa kondisi latihan.

## Persiapan DI RUMAH (jangan nunggu di lokasi)
- `pip install ultralytics onnxruntime pyyaml opencv-python` di laptop; pastikan `nvidia-smi` jalan.
- Download `yolo11n.pt` sekali (jalankan `python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"` saat ada internet) dan simpan di folder kit.
- Mini PC kapal: cukup `python3-opencv`, `numpy`, `pyyaml` (skrip rekam tidak butuh ROS/ultralytics).
- Edit `classes.yaml`: nama + urutan kelas sesuai objek lomba (urutan = ID kelas).
- Latihan satu putaran penuh pakai video HP (`1_record.py --cams video.mp4`) supaya di lokasi tinggal jalan.

## Langkah di lokasi

**1. Rekam (mini PC, node vision dimatikan dulu)**
```
python3 1_record.py --cams 0 1 --tag pagi --interval 0.5 --fourcc MJPG
```
Jalankan kapal RC manual sepanjang rute lomba dari sudut pandang kapal, termasuk mendekat/menjauh dari objek, lewat area silau, dan tepi lintasan. Ganti `--tag` tiap ganti kondisi (pagi, siang, mendung). Stop dengan Ctrl+C. Salin ke laptop: `rsync -av ~/kki_data/raw/ laptop:~/kki_data/raw/`.

**2. Kalibrasi HSV (laptop)**
```
python3 2_calibrate_hsv.py --images ~/kki_data/raw
```
Gambar kotak di DALAM objek (jangan kena air), ENTER ambil, `c` lewati.

**3. Auto-label + cek visual**
```
python3 3_autolabel_hsv.py --images ~/kki_data/raw --preview
```
Lihat beberapa gambar di `raw/preview/`. Kalau banyak yang salah, kalibrasi ulang atau atur `params` di `classes.yaml`. Label yang sudah ada TIDAK ditimpa.

**4. Koreksi di LabelImg**
Open Dir = folder `cam*`, Change Save Dir = folder yang sama, format YOLO. Fokus ke daftar di `raw/review_list.txt`; sisanya cukup di-skim cepat.

**5. Split + train + export**
```
python3 4_split.py --raw ~/kki_data/raw --out ~/kki_data/dataset
python3 5_train_export.py --data ~/kki_data/dataset/data.yaml --name lomba_v1
```
Hasil: `~/kki_model/lomba_v1.onnx`. Skrip menampilkan mAP50 val dan bentuk output ONNX (kanal harus 4 + jumlah kelas).

**6. Ronde 2 (kalau ada waktu / kondisi berubah)**
Rekam lagi, lalu `python3 6_autolabel_model.py --weights runs/lomba_v1/weights/best.pt --images ~/kki_data/raw` (hanya gambar baru yang diproses), koreksi review_list, split, train ulang dengan `--weights runs/lomba_v1/weights/best.pt`.

## Pasang ke kapal
```
ros2 run kki_26 vision1 --ros-args -p model_path:=$HOME/kki_model/lomba_v1.onnx
```
Decoder di `vision_logic.hpp` otomatis baca jumlah kelas & tidak pakai objectness, jadi YOLO11n tinggal pakai. Yang MASIH perlu kamu sesuaikan: logika per-kelas yang di-hardcode (0 = hijau, 1 = merah, 2 = sbox, 3 = ubox) di `vision_node*.cpp`, filter warna `min_sat_`/`min_val_`, dan `input_width`/`input_height` harus sama dengan `--export-imgsz` (default 384 640).

## Jebakan yang sering bikin sial
- **Air biru + objek biru**: kelas biru gampang salah dideteksi di air; cek preview, naikkan `min_solidity`/`min_area`, atau pakai `ignore_top`.
- **Pantulan/silau** terbaca sebagai objek: itu yang bakal muncul di review_list; koreksi atau hapus kotaknya.
- **Frame kembar**: val acak per frame menipu; makanya `4_split.py` memisah per blok. Jangan diubah ke acak.
- **Gambar tanpa objek** (file .txt kosong) itu valid dan berguna sebagai background; jangan dihapus.
- Satu `data.yaml` = satu putaran; kalau mau gabung dengan sesi lain, jalankan `4_split.py` lagi dari folder `raw` yang sama.
- Target kasar: 300-600 gambar berlabel dari berbagai kondisi sudah cukup untuk 3-4 kelas warna solid.
