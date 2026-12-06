# KKI Vision Kit

Kumpulan skrip Python untuk melatih model YOLO11n yang mendeteksi objek lomba di kapal ASV. Alurnya mulai dari merekam gambar di kamera kapal, melabel, melatih, sampai mengekspor model ke ONNX untuk node C++ di ROS2.

Ada empat kelas dan urutannya tidak boleh diubah karena sama dengan kode C++ di kapal.

| ID | Kelas |
|----|-------|
| 0 | hijau |
| 1 | merah |
| 2 | sbox |
| 3 | ubox |

## Isi repo

```
vision_kit/   skrip dan classes.yaml
docs/         panduan langkah demi langkah
requirements.txt
```

Skrip diberi nomor sesuai urutan pakai.

| Skrip | Fungsi |
|-------|--------|
| 1_record.py | rekam frame dari kamera atau video, frame blur dan kembar dibuang |
| 2_calibrate_hsv.py | kalibrasi rentang warna HSV |
| 3_autolabel_hsv.py | label otomatis dengan HSV |
| 4_split.py | bagi dataset jadi train dan val per blok frame |
| 5_train_export.py | latih YOLO11n lalu ekspor ONNX |
| 6_autolabel_model.py | label otomatis dengan model, ada montase untuk cek cepat |
| 7_select_diverse.py | pilih gambar paling beragam dari rekaman besar |
| 9_node_view.py | buat salinan dataset seperti yang dilihat node C++ di kapal |
| 10_review_queue.py | cari gambar yang masih membingungkan model |
| 11_oversample.py | gandakan gambar sesi lomba di folder train |
| 12_kalibrasi_autolabel.py | ukur seberapa jauh model boleh dipercaya sebagai pelabel |

## Persiapan

Di laptop yang punya GPU.

```bash
pip install -r requirements.txt
```

Unduh `yolo11n.pt` sekali saja saat ada internet, lalu simpan di folder `vision_kit`. Di lokasi lomba internetnya belum tentu ada.

Di mini PC kapal cukup `python3-opencv`, `numpy`, dan `pyyaml`, karena skrip rekam tidak butuh ROS maupun ultralytics.

Nama dan urutan kelas diatur di `vision_kit/classes.yaml`. Rentang HSV untuk sbox dan ubox di file itu masih contoh awal, jadi harus dikalibrasi ulang.

## Alur singkat

```bash
cd vision_kit

# di mini PC, rekam sambil kapal dijalankan manual
python3 1_record.py --cams 0 1 --tag pagi --interval 0.5 --fourcc MJPG

# di laptop
python3 4_split.py --raw ~/kki_data/raw --out ~/kki_data/dataset
python3 5_train_export.py --data ~/kki_data/dataset/data.yaml --name lomba_v1
```

Hasilnya `~/kki_model/lomba_v1.onnx`. Pasang di kapal dengan perintah ini.

```bash
ros2 run kki_26 vision1 --ros-args -p model_path:=$HOME/kki_model/lomba_v1.onnx
```

`input_width` dan `input_height` di node harus sama dengan `--export-imgsz` saat ekspor, yaitu 384 640 kalau tidak diubah.

## Panduan lengkap

- `docs/CARA_KERJA_SIMPLE.txt` untuk alur ronde 1 sampai 3 dari awal
- `docs/CARA_PAKAI_VISION.md` untuk alur satu putaran dan jebakan di lapangan
- `docs/CARA_PAKAI_SKALA_BESAR.md` untuk pool sekitar 20 ribu frame
- `docs/PANDUAN_AUTOLABEL_V2.md` untuk auto-label versi 2

## Yang belum teruji

Training dan ekspor dengan data asli belum pernah dijalankan. `10_review_queue.py` juga baru dites dengan ultralytics tiruan, dan perbaikan auto-label v2 baru dites dengan data sintetis. Hasilnya di gambar air dan silau yang asli masih perlu dicek.

## Catatan

Folder data, model `.pt`, dan file `.onnx` tidak ikut di repo karena ukurannya besar. Semuanya diabaikan lewat `.gitignore`.
