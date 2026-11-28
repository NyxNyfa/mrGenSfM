# Panduan Lengkap Test End-to-End: `mrGenSfM` v5.0 (Plan A Native Windows GPU & Plan B `GenSfM-Lite` CPU+RAM)

Dokumen ini berisi daftar langkah pengujian **end-to-end** yang terstruktur dan dapat langsung diikuti untuk memverifikasi:
1. **Plan A (`high_gpu`)** — Rekonstruksi penuh `GenSfM` **100% Native di Windows (GPU 4GB VRAM, 0% WSL, 0% `nvcc`)**.
2. **Plan B (`lite_cpu`)** — Model ringan **`GenSfM-Lite` (4-Step ONNX INT8/FP32, 100% CPU + RAM, 0 MB VRAM)** mulai dari training di Colab All-in-One hingga inferensi di `Meshroom.exe`.
3. **Evaluasi & Tabel Paper** — Pengumpulan metrik kuantitatif otomatis (`PSNR`, `SSIM`, `Acc@5°`, `Chamfer Distance`, `F-Score`, `VRAM`, `RAM`, `Latency`) ke folder `D:\Meshroom\GenSfm native\paper_assets\tables\`.

---

## Prasyarat Verifikasi Awal

- **Meshroom:** `D:\Meshroom\Meshroom-2025.1.0\Meshroom.exe`
- **Plugin terdaftar:** `D:\Meshroom\Meshroom-2025.1.0\plugins\mrGenSfM` (junction ke `D:\Meshroom\mrGenSfM`)
- **Python 3.11 venv native Windows:** `D:\Meshroom\mrGenSfM\venv\Scripts\python.exe` (dibuat oleh `setup_windows.bat` / `setup_windows.ps1`)
- **Cache bobot Plan A (lokal):** `D:\Meshroom\mrGenSfM\models\gensfm_full\pipeline.json` *(jika kosong, otomatis diunduh dari Hugging Face `dotblue/GenSfm`)*
- **Notebook Colab All-in-One Plan B:** `D:\Meshroom\GenSfm native\colab_notebooks\GenSfM_Lite_AllInOne_Colab.ipynb`

---

## Bagian 1 — Test Otomatis Unit, Paritas Numerik & Smoke E2E (CLI PowerShell)

Jalankan 3 suite pengujian otomatis berikut untuk memastikan seluruh komponen inti dalam kondisi `OK` sebelum uji GUI:

```powershell
# 1. Uji paritas Pure-PyTorch SparseConv3d (<1e-5 vs nn.Conv3d), ModernGL 3DGS/UV, & Fast Projector
& "D:\Meshroom\mrGenSfM\venv\Scripts\python.exe" "D:\Meshroom\mrGenSfM\tests\test_sparse_conv_parity.py" -v

# 2. Uji regresi pipeline Meshroom, masking, konversi kamera AliceVision, & GLB/OBJ/PLY
& "D:\Meshroom\mrGenSfM\venv\Scripts\python.exe" "D:\Meshroom\mrGenSfM\tests\test_plugin_pipeline.py" -v

# 3. Uji end-to-end siklus penuh Plan B (Stage 1 -> Stage 2 -> 4-step Distill -> ONNX INT8/FP32 -> CPU Inference 0 MB VRAM)
& "D:\Meshroom\mrGenSfM\venv\Scripts\python.exe" "D:\Meshroom\mrGenSfM\tests\test_gensfm_lite_e2e.py" -v
```

**Kriteria Lulus:**
- [ ] `test_sparse_conv_parity.py`: `4/4 OK`
- [ ] `test_plugin_pipeline.py`: `9/9 OK`
- [ ] `test_gensfm_lite_e2e.py`: `1/1 OK` (selesai ~30 detik di CPU, ukuran bundle ONNX < 100 MB, 0 MB VRAM)

---

## Bagian 2 — Test End-to-End Plan A di GUI `Meshroom.exe` (Native Windows 4GB GPU, 0% WSL)

### Test 2A: Mode HQ ModernGL (`optimizeTexture = True`) pada 4 Foto Bersih (`wagon`)
1. Buka `D:\Meshroom\Meshroom-2025.1.0\Meshroom.exe`.
2. Pilih menu **File $\rightarrow$ New Pipeline $\rightarrow$ GenSfM**.
3. Drag 4 gambar dari `D:\Meshroom\GenSfm\assets\example\wagon\` (`00.png`–`03.png`) ke panel **Images**.
4. Klik node **`GenSfM_1`** lalu pastikan parameter berikut di panel atribut:
   - `modelProfile`: **`auto`** *(atau `high_gpu`)*
   - `executionBackend`: **`native_windows`**
   - `maskingStrategy`: **`existing_alpha`** *(karena foto wagon sudah RGBA transparan)*
   - `lowVramMode`: **`True`** *(wajib dicentang untuk GPU 4GB VRAM)*
   - `optimizeTexture`: **`True`** *(HQ ModernGL 100-view 3DGS + `F.grid_sample` 2000-step Adam)*
   - `steps`: **`25`**, `seed`: **`1`**
5. Klik tombol **Start**.
6. Pantau tab **Log** pada node `GenSfM_1`:
   - [ ] Muncul `[Auto-Detect] Detected NVIDIA GPU ... -> selected profile 'high_gpu'`
   - [ ] Muncul `SPARSE_BACKEND=pytorch` (tidak ada panggilan `wsl.exe` sama sekali)
   - [ ] Tidak terjadi CUDA Out-of-Memory (OOM) pada GPU 4GB
   - [ ] Node `GenSfM_1` dan `Publish_Outputs` berubah **hijau** dalam ~3.5–4.5 menit
7. **Klik dua kali** node `GenSfM_1`:
   - [ ] Mesh 3D bertekstur utuh 360° dan 4 frustum kamera tampil terang & tajam di **3D Viewport**.
   - [ ] Folder `Published_Output` berisi: `mesh.obj`, `mesh.mtl`, `mesh_texture.png`, `mesh.glb`, `gaussian.ply`, `sfmData.abc`.

### Test 2B: Mode Cepat (`optimizeTexture = False` — Fast Photo Projection + Gaussian kNN)
1. Pada proyek yang sama (atau proyek baru dengan 4 foto `wagon`), klik node **`GenSfM_1`** dan ubah:
   - `optimizeTexture`: **`False`** *(hilangkan centang)*
2. Klik **Start** dan catat total waktu eksekusi.
   - [ ] Tahap baking tekstur selesai jauh lebih cepat (~5–10 detik, tanpa 100-view render & Adam 2000 step).
   - [ ] Klik dua kali `GenSfM_1`: mesh tetap bertekstur penuh 360° (sisi terlihat dari foto asli, sisi belakang terisi warna kNN 3D Gaussian).

### Test 2C: Foto Nyata Ber-Background (`auto_rembg` Native Windows tanpa WSL)
1. Buat proyek baru: **File $\rightarrow$ New Pipeline $\rightarrow$ GenSfM**.
2. Drag **4 foto nyata dari sudut berbeda** (mis. dari `D:\Meshroom\dataset astro\` atau `Patung Astronot`, pilih sudut depan, kanan, belakang, kiri).
3. Pada node **`GenSfM_1`**, pastikan:
   - `maskingStrategy`: **`auto_rembg`**
   - `modelProfile`: **`auto`**
   - `executionBackend`: **`native_windows`**
4. Klik **Start**.
   - [ ] Log menampilkan `Executing native Windows AI background removal (u2net) via plugin venv...` (0% WSL).
   - [ ] Inspect output lanjutan `input-rgba-00..03.png` di 2D Viewer untuk memastikan objek terpotong bersih dari background.
   - [ ] Klik dua kali `GenSfM_1` untuk memverifikasi objek 3D utuh di 3D Viewport.

### Test 2D: Pipeline Modular `GenSfM_RemBG` (Opsional)
1. Pilih **File $\rightarrow$ New Pipeline $\rightarrow$ GenSfM_RemBG**.
2. Pastikan pada `GenSfM_1`: `executionBackend = native_windows`, `modelProfile = auto`, `maskingStrategy = external_masks`, `inputMasks = {RemBG_1.outputMasks}`.
3. Drag 4 foto nyata $\rightarrow$ klik **Start** $\rightarrow$ pastikan mask `RemBG_1` diteruskan bersih ke `GenSfM_1`.

---

## Bagian 3 — Simulasi Pengguna Baru & Packaging Release Zip

### Test 3A: Simulasi `git clone` $\rightarrow$ `setup_windows.bat` (Pengguna Baru)
1. Push repositori `D:\Meshroom\mrGenSfM` ke GitHub Anda (folder `venv/`, `.tools/`, `models/`, `dist/` sudah otomatis di-ignore).
2. Di komputer/folder uji baru:
   ```powershell
   git clone https://github.com/<USERNAME>/mrGenSfM.git "Meshroom-2025.1.0\plugins\mrGenSfM"
   ```
3. Klik ganda `setup_windows.bat` di dalam `plugins\mrGenSfM\`:
   - [ ] Otomatis mendeteksi GPU NVIDIA $\ge$ 4GB (`gpu` profile) atau laptop tanpa GPU (`lite` profile ~150 MB).
   - [ ] Berhasil membuat `venv` Python 3.11 tanpa meminta user menginstall WSL, `nvcc`, atau Visual Studio.
4. Buka `Meshroom.exe` $\rightarrow$ node **`GenSfM`** langsung muncul di kategori `Sparse Reconstruction / AI`.

### Test 3B: Membuat Paket GitHub Release Zip Siap Ekstrak (Ala `mrSegmentation`)
```powershell
# Paket Full GPU + Lite CPU
powershell -ExecutionPolicy Bypass -File "D:\Meshroom\mrGenSfM\scripts\package_release_zip.ps1" -Variant full-gpu -Version 5.0.0

# (Setelah bobot ONNX Plan B siap) Paket Ultra-Ringan Lite CPU Only
powershell -ExecutionPolicy Bypass -File "D:\Meshroom\mrGenSfM\scripts\package_release_zip.ps1" -Variant lite-cpu -Version 5.0.0
```
- [ ] File zip terbentuk di `D:\Meshroom\mrGenSfM\dist\mrGenSfM-v5.0.0-win64-*.zip`.

---

## Bagian 4 — Training Plan B di Google Colab (1 Notebook All-in-One) & Test CPU+RAM Only

### Step 4A: Jalankan Notebook All-in-One di Google Colab
1. Unggah [GenSfM_Lite_AllInOne_Colab.ipynb](file:///d:/Meshroom/GenSfm%20native/colab_notebooks/GenSfM_Lite_AllInOne_Colab.ipynb) ke Google Colab.
2. Pada **Section 0 (Konfigurasi)**, isi `REPO_URL` dengan URL GitHub `mrGenSfM` Anda dan tentukan folder Google Drive `DRIVE_WORK_DIR`.
3. *(Disarankan pertama kali)* Set `RUN_SYNTHETIC_SMOKE_TEST = True` lalu jalankan semua sel pada runtime **T4/L4 murah** (~2 menit) untuk memastikan seluruh alur Drive $\rightarrow$ Train $\rightarrow$ Distill $\rightarrow$ ONNX Export berjalan 100% mulus sebelum memakai kredit A100.
4. Untuk training sesungguhnya (memanfaatkan 500+ Colab credits secara hemat):
   - **Section 1 (Dataset Prep):** Gunakan runtime **L4 / T4 GPU** (~50–70 kredit) untuk pre-ekstraksi dataset multi-view (`ABO` / `Toys4K` / `GSO` / subset `Objaverse-LVIS`) menjadi `.npz` shards di Drive.
   - **Section 2, 3, 4 (Stage 1, Stage 2, & 4-Step Distillation):** Ganti runtime ke **A100 GPU** (`bf16` aktif, auto-resume checkpoint ke Drive jika sesi terputus).
   - **Section 5 (Export ONNX INT8/FP32 & Zip):** Ganti kembali ke **L4 / T4 / CPU** $\rightarrow$ menghasilkan `gensfm_lite_v1.zip` (~95 MB, berisi 5 file `.onnx`).

### Step 4B: Test Final Plan B (`lite_cpu`) di Laptop Windows — **0 MB VRAM!**
1. Ekstrak `gensfm_lite_v1.zip` dari Google Drive ke:
   ```text
   D:\Meshroom\mrGenSfM\models\gensfm_lite_v1\
   ├── encoder_dinov2s.onnx
   ├── stage1_dit_4step.onnx
   ├── stage1_dec.onnx
   ├── stage2_triplane_4step.onnx
   ├── sdf_mlp.onnx
   └── model_manifest.json
   ```
2. Uji via CLI terlebih dahulu (memastikan 0 MB VRAM):
   ```powershell
   $env:PYTHONPATH = "D:\Meshroom\mrGenSfM"
   & "D:\Meshroom\mrGenSfM\venv\Scripts\python.exe" -m gensfm_core.gensfm_runner `
     --input "D:\Meshroom\GenSfm\assets\example\wagon" `
     --output-dir "D:\Meshroom\GenSfm native\results\milestone2_planB_lite_cpu" `
     --model-profile lite_cpu `
     --execution-mode native_windows `
     --masking-mode existing_alpha `
     --steps 4 `
     --generate-synthetic-views 8
   ```
3. Uji via GUI `Meshroom.exe`:
   - Buka pipeline **GenSfM**, drag 2–4 foto.
   - Pada node `GenSfM_1`, set **`modelProfile` = `lite_cpu`**, **`executionBackend` = `native_windows`**, **`steps` = `4`**.
   - Klik **Start** dan buka **Task Manager $\rightarrow$ Performance**:
     - [ ] **GPU Dedicated VRAM = 0%** (tidak memakai GPU sama sekali).
     - [ ] **System RAM ~2.5–4.5 GB**.
     - [ ] Selesai dalam **~30–120 detik** dan menghasilkan `mesh.obj`, `mesh.glb`, `gaussian.ply`, `sfmData.abc`.

---

## Bagian 5 — Evaluasi Kuantitatif & Pembaruan Tabel Paper

Jalankan `benchmark_suite.py` pada setiap folder hasil uji (Plan A HQ, Plan A Fast, dan Plan B Lite CPU) untuk memperbarui tabel Markdown, CSV, JSON, dan LaTeX di `D:\Meshroom\GenSfm native\paper_assets\tables\`:

```powershell
$env:PYTHONPATH = "D:\Meshroom\mrGenSfM"
& "D:\Meshroom\mrGenSfM\venv\Scripts\python.exe" "D:\Meshroom\mrGenSfM\tests\benchmark_suite.py" `
  --run-dir "D:\Meshroom\GenSfm native\results\milestone2_planB_lite_cpu" `
  --method "Plan B: GenSfM-Lite v1.0 (ONNX INT8/FP32, 4-Step)" `
  --dataset "wagon" `
  --hardware "Windows CPU + RAM Only (0 MB VRAM)" `
  --peak-vram-mb 0 `
  --peak-ram-gb 2.8 `
  --model-size-mb 95.0 `
  --latency-sec 30.0 `
  --out-tables-dir "D:\Meshroom\GenSfm native\paper_assets\tables"
```

---

## Troubleshooting Cepat

| Gejala | Penyebab & Solusi |
| :--- | :--- |
| `Native Windows GPU runtime venv not found` | Jalankan `setup_windows.bat` 1 kali di dalam folder `mrGenSfM`. |
| `GenSfM-Lite ONNX weights not found` | Anda memilih `modelProfile=lite_cpu` tetapi 5 file `.onnx` belum diletakkan di `mrGenSfM\models\gensfm_lite_v1\`. Gunakan `high_gpu` atau ekspor dulu via Notebook Colab All-in-One. |
| Mesh tidak langsung muncul di 3D Viewport Meshroom | Meshroom tidak auto-load 3D mesh saat selesai; **klik dua kali** node `GenSfM_1` (atau klik ikon **Mata**) di Graph Editor. |
| Peringatan `NumPy 1.x` pada `pyalicevision` di log CLI | Normal saat dijalankan dari `venv` mandiri — `camera_converter.py` otomatis memakai `aliceVision_convertSfMFormat.exe` sehingga `sfmData.abc` tetap terbentuk valid 100%. |
