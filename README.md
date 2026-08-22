# 3D Generative Shape Model

Generative model untuk menghasilkan bentuk 3D baru dari ruang latent menggunakan neural field.

Proyek ini mengimplementasikan Occupancy Network berbasis auto-decoder dan Variational Autoencoder (VAE) untuk mempelajari distribusi bentuk 3D dari dataset ModelNet40. Sistem mampu menghasilkan mesh 3D baru (bukan rekonstruksi), menampilkannya secara interaktif di browser, dan melakukan interpolasi halus antar bentuk.

## 📋 Daftar Isi

- [TL;DR](#tldr)
- [Problem](#problem)
- [Solution](#solution)
- [How It Works](#how-it-works)
- [Key Features](#key-features)
- [Example Results](#example-results)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Docker](#docker)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License & Credits](#license--credits)

## TL;DR

| Aspek | Deskripsi |
|-------|-----------|
| **Apa?** | Model generatif 3D yang menghasilkan bentuk baru dari noise acak |
| **Untuk siapa?** | Peneliti AI, pengembang 3D, desainer, dan siapa pun yang tertarik dengan generative modeling 3D |
| **Masalah apa?** | Membuat bentuk 3D baru secara otomatis tanpa input manual — tantangan dalam representasi 3D generatif |
| **Bagaimana solusinya?** | Menggabungkan Occupancy Network (untuk representasi bentuk) dan VAE (untuk generative sampling) |
| **Output utama?** | Mesh 3D (.glb) yang dapat dilihat di browser Three.js |

## Problem

Pembuatan bentuk 3D baru secara manual membutuhkan keahlian dan waktu yang signifikan.

Metode tradisional memerlukan pemodel 3D terampil untuk membuat setiap model dari awal. Pendekatan generative berbasis deep learning dapat menghasilkan bentuk baru secara otomatis, tetapi tantangannya terletak pada:

- Representasi 3D yang efisien dan fleksibel (voxel terlalu berat, point cloud tidak memiliki permukaan)
- Menghasilkan bentuk yang koheren dan bervariasi
- Mempelajari distribusi bentuk dari data 3D yang terbatas

Proyek ini menjawab tantangan tersebut dengan pendekatan neural field (Occupancy Network) yang dikombinasikan dengan VAE untuk generative modeling di ruang latent.

## Solution

Sistem bekerja dalam tiga tahap utama:

### 1. Representasi Bentuk

Setiap mesh 3D direpresentasikan sebagai latent code (256 dimensi) menggunakan Occupancy Network auto-decoder. Network dilatih untuk memprediksi apakah sebuah titik 3D berada di dalam atau di luar permukaan objek.

### 2. Generative Modeling

VAE dilatih di atas latent codes untuk mempelajari distribusi bentuk. Dari VAE, kita dapat mensampling latent code baru yang belum pernah ada sebelumnya.

### 3. Rendering

Latent code yang dihasilkan VAI dievaluasi pada grid 3D, dikonversi menjadi mesh menggunakan Marching Cubes, dan ditampilkan di browser via Three.js.

## How It Works

### Simple View

- **Dataset** → Ribuan mesh 3D (kursi, mobil) dinormalisasi dan di-sampling menjadi jutaan titik dengan label di dalam/di luar permukaan
- **Training** → Occupancy Network belajar memprediksi label titik berdasarkan koordinat dan latent code per shape
- **Generative** → VAE belajar distribusi latent codes, memungkinkan sampling bentuk baru
- **Rendering** → Bentuk baru dievaluasi pada grid 3D dan dikonversi menjadi mesh

### Technical View

| Komponen | Fungsi |
|----------|--------|
| **Point Sampling** | 30% uniform + 70% near-surface (sigma 0.1 & 0.01) — 50.000 titik per shape |
| **Occupancy Labeling** | Menggunakan mesh-to-sdf untuk labeling INSIDE/OUTSIDE (robust untuk non-watertight mesh) |
| **Occupancy Auto-Decoder** | MLP 8-layer dengan skip connection + positional encoding Fourier. Input: encoded XYZ + latent code 256-dim |
| **Positional Encoding** | 6 frequency bands: sin/cos mapping untuk mengatasi spectral bias MLP |
| **VAE** | Encoder: 3-layer MLP (256→512→512→256), Decoder: 4-layer MLP (64→256→512→512→256) |
| **Marching Cubes** | Konversi grid occupancy 48³ ke mesh dengan iso-level 0.5 + cleanup komponen terbesar |

## Key Features

### User-facing Features

| Fitur | Deskripsi |
|-------|-----------|
| 🎲 **Generate Shape Baru** | Hasilkan bentuk 3D baru dari noise acak (bukan rekonstruksi) |
| 🔄 **Interpolasi** | Transisi halus antara dua bentuk di ruang latent |
| 🖥️ **Viewer Interaktif** | Putar, zoom, dan ganti mesh di browser (Three.js) |
| 📁 **Export GLB** | Mesh tersedia dalam format .glb standar |

### Technical Capabilities

| Kemampuan | Deskripsi |
|-----------|-----------|
| **Implicit Neural Representation** | Representasi bentuk sebagai fungsi kontinu (occupancy field) |
| **Auto-Decoder** | Latent code per shape dioptimasi bersama bobot network (tanpa encoder) |
| **Beta-VAE** | Kontrol trade-off rekonstruksi vs latent space smoothness (β=2.0) |
| **KL Annealing** | Warmup KL loss untuk menghindari posterior collapse |
| **EMA** | Exponential Moving Average untuk generalisasi lebih baik |
| **Mixed Precision** | FP16 training untuk speed 2x (jika GPU) |
| **Gradient Accumulation** | Efektif batch size lebih besar tanpa OOM |

## Example Results

### Generated Shapes (dari VAE prior)

| Shape 1 | Shape 2 | Shape 3 |
|---------|---------|---------|
| 10,630 vertices, 21,004 faces | 9,961 vertices, 19,728 faces | 6,862 vertices, 13,548 faces |

### Performance Metrics

| Metrik | Nilai |
|--------|-------|
| Validation Accuracy | 72% |
| Training Shapes | 746 |
| Validation Shapes | 187 |
| Latent Dimension | 256 |
| VAE Latent Dimension | 64 |
| Grid Resolution | 48³ (110,592 points) |
| Generation Time | ~8-10 detik per shape (CPU) |

## Architecture

### Simple Architecture Explanation

Pengguna berinteraksi dengan web interface. Frontend (Three.js) menampilkan mesh 3D dan mengirim request generate ke backend. Backend (Flask) memuat model yang sudah dilatih, menghasilkan latent code baru dari VAE, mengevaluasi occupancy network pada grid 3D, dan mengonversinya menjadi mesh. Mesh kemudian dikirim kembali ke browser untuk ditampilkan.

### Technical Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                            DATA PIPELINE                            │
├─────────────────────────────────────────────────────────────────────┤
│  Mesh (.off/.obj) → Normalisasi → Point Sampling → Occupancy Label  │
│  (ModelNet40)       [-1,1]³      50k pts/shape   mesh-to-sdf        │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│                       OCCUPANCY NETWORK                             │
├─────────────────────────────────────────────────────────────────────┤
│  Input: (xyz_enc, latent)  →  8-layer MLP + skip → logit occupancy  │
│  Latent dim: 256, Hidden: 512, Frequencies: 6                       │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│                         VAE GENERATIVE                              │
├─────────────────────────────────────────────────────────────────────┤
│  Encoder: 3-layer MLP (256→512→512→256)                             │
│  Decoder: 4-layer MLP (64→256→512→512→256)                          │
│  Beta-VAE: β=2.0, KL Annealing                                      │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│                       RENDERING PIPELINE                            │
├─────────────────────────────────────────────────────────────────────┤
│  VAE sample → Occupancy Grid (48³) → Marching Cubes → Mesh (.glb)   │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      WEB VIEWER (Three.js)                          │
├─────────────────────────────────────────────────────────────────────┤
│  OrbitControls (rotate/zoom) + GLTF Loader + Generate API           │
└─────────────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Technology | Role | Why It Is Used |
|-----------|------|----------------|
| **PyTorch 2.x** | Deep Learning Framework | Fleksibel, support auto-diff, mixed precision, dan deployment |
| **PyTorch 3D** | 3D Operations | Mesh processing, point sampling, marching cubes |
| **Trimesh** | Mesh Processing | Load, normalize, repair mesh (.obj/.off) |
| **mesh-to-sdf** | Occupancy Labeling | Menghasilkan SDF untuk mesh non-watertight |
| **scikit-image** | Marching Cubes | Konversi occupancy grid ke mesh |
| **SQLAlchemy + Alembic** | ORM + Migration | Versioned database schema, bukan CREATE TABLE manual |
| **PostgreSQL** | Database | Menyimpan shape metadata, sampled points, latent codes |
| **Docker** | Containerization | Menjalankan PostgreSQL secara konsisten di semua lingkungan |
| **Flask** | Web Server | Ringan, CORS support, API untuk generate |
| **Three.js** | 3D Viewer | WebGL-based viewer interaktif di browser |
| **GLTFLoader** | Mesh Loader | Load .glb file di Three.js |
| **Poetry** | Dependency Management | Lock dependency, reproducible environment |
| **Hydra** | Configuration | Config per-experiment, bukan hardcode di script |
| **Weights & Biases** | Experiment Tracking | Lacak loss/accuracy per eksperimen (opsional) |
| **Black, Ruff, isort** | Code Quality | Standar kode rapi ala perusahaan |

## Requirements

### Required

| Requirement | Version | Keterangan |
|------------|---------|-----------|
| Python | 3.11+ | Bahasa utama project |
| Poetry | 1.8+ | Dependency management |
| Docker | 24.0+ | Menjalankan PostgreSQL container |
| PostgreSQL | 15+ | Database (via Docker) |
| GPU (NVIDIA) | - | Sangat disarankan untuk training. CPU hanya untuk inference/demo |

### Recommended

| Requirement | Version | Keterangan |
|------------|---------|-----------|
| RAM | 16GB+ | Untuk training dengan 933 shapes × 50k points |
| Disk Space | 10GB+ | Dataset ModelNet40 (~1.5GB) + checkpoint |
| CUDA | 11.8+ | Untuk GPU acceleration (jika pakai NVIDIA) |

## Quick Start

### Option A — Quick Start (Generate + Viewer)

```bash
# 1. Clone dan masuk ke direktori
cd 3d-generative-shape-model

# 2. Install dependencies
poetry install

# 3. Jalankan PostgreSQL
docker compose up -d

# 4. Run migration database
poetry run alembic upgrade head

# 5. Generate shapes dan start viewer
poetry run python scripts/demo.py --all
```

### Option B — Manual Setup

#### 1. Environment Setup

```bash
# Install Poetry (jika belum)
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install

# Aktifkan environment
poetry shell
```

#### 2. Database Setup

```bash
# Start PostgreSQL
docker compose up -d

# Apply migrations
poetry run alembic upgrade head

# Verifikasi
docker exec -it shape3d_postgres psql -U shape3d -d shape3d_db -c "\dt"
```

#### 3. Download Dataset

```bash
# Download ModelNet40 (1.5GB)
python scripts/01_download_and_index_dataset.py

# Normalisasi mesh
python scripts/02_normalize_meshes.py
```

#### 4. Training

```bash
# Sample points (proses 933 shapes, ~4 jam di CPU)
python scripts/04_sample_and_persist.py

# Train occupancy network (72% accuracy, ~5 jam di CPU)
python scripts/19_train_full_improved_fixed.py

# Train VAE (~15 menit di CPU)
python scripts/10_train_shape_vae_v2.py
```

#### 5. Generate & Viewer

```bash
# Generate 3 shapes
python scripts/demo.py --generate

# Start viewer
python scripts/demo.py --serve
```

## Usage

### Web Viewer

Buka `http://localhost:8000`

Gunakan mouse untuk:

- **Drag** → Rotate objek
- **Scroll** → Zoom in/out
- Pilih mesh lain dari dropdown di kanan atas
- Klik "Generate New Shape" untuk membuat bentuk baru secara acak
- Klik "Reset View" untuk mengembalikan kamera ke posisi awal

### Command Line

```bash
# Generate shapes (tanpa viewer)
poetry run python scripts/demo.py --generate

# Start viewer (tanpa generate)
poetry run python scripts/demo.py --serve

# Generate + viewer (default)
poetry run python scripts/demo.py --all
```

## API Reference

### Generate Shape

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | /api/generate | Generate mesh baru dari latent space |

#### Request

```http
POST /api/generate HTTP/1.1
Host: localhost:8000
```

#### Response

```json
{
  "mesh_url": "/meshes/latest.glb",
  "generation_time_ms": 2930,
  "success": true
}
```

#### Status Codes

| Code | Description |
|------|-------------|
| 200 | Success — mesh generated |
| 500 | Internal error |

### Serve Files

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | HTML viewer |
| GET | /viewer.js | Three.js JavaScript |
| GET | /meshes/<filename> | Serve .glb mesh file |

## Testing

### Run Unit Tests

```bash
poetry run pytest tests/ -v
```

### Test Coverage

```bash
poetry run pytest --cov=src tests/
```

### Test Types

| Test | File | Purpose |
|------|------|---------|
| Point Sampler | test_point_sampler.py | Verifikasi sampling uniform dan near-surface |
| Occupancy Labeler | test_occupancy_labeler.py | Verifikasi labeling INSIDE/OUTSIDE |
| Shape Repository | test_shape_repository.py | Verifikasi CRUD database |

## Docker

### Quick Docker Start

```bash
# Start PostgreSQL only
docker compose up -d

# Stop
docker compose down

# Start with logs
docker compose up
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| POSTGRES_USER | shape3d | Database user |
| POSTGRES_PASSWORD | shape3d_dev_password | Database password |
| POSTGRES_DB | shape3d_db | Database name |
| DATABASE_URL | postgresql://... | Full connection string |

### Production Configuration

Untuk production, ganti password default:

```yaml
environment:
  POSTGRES_USER: ${DB_USER:-shape3d}
  POSTGRES_PASSWORD: ${DB_PASSWORD:-your_secure_password}
  POSTGRES_DB: ${DB_NAME:-shape3d_db}
```

## Project Structure

```
3d-generative-shape-model/
├── src/shape_gen/                        # Main package
│   ├── data/                             # Dataset, point sampling, occupancy labeling
│   │   ├── point_sampler.py
│   │   ├── occupancy_labeler.py
│   │   ├── occupancy_dataset.py
│   │   └── balanced_occupancy_dataset_v2.py
│   ├── networks/                         # Model architectures
│   │   ├── occupancy_network.py          # Auto-decoder
│   │   ├── shape_latent_vae.py           # VAE
│   │   └── positional_encoding.py        # Fourier encoding
│   ├── rendering/                        # Grid evaluation, marching cubes
│   │   ├── grid_evaluator.py
│   │   ├── marching_cubes_converter.py
│   │   └── shape_generation_pipeline.py
│   ├── training/                         # Training loops
│   │   ├── auto_decoder_trainer.py
│   │   ├── vae_trainer.py
│   │   └── ema.py
│   ├── db/                               # Database models & repositories
│   │   ├── models.py
│   │   ├── session.py
│   │   ├── shape_repository.py
│   │   └── sampled_point_repository.py
│   └── utils/                            # Visualization & utilities
│       ├── visualization.py
│       └── latent_space_visualization.py
├── scripts/
│   ├── demo.py                           # Main demo script
│   ├── 02_normalize_meshes.py
│   ├── 04_sample_and_persist.py
│   ├── 10_train_shape_vae_v2.py
│   └── 19_train_full_improved_fixed.py
├── web/
│   ├── index.html                        # Three.js viewer
│   ├── viewer.js
│   └── static/meshes/                    # Generated .glb files
├── checkpoints/                          # Trained models
├── configs/                              # Hydra configs
├── tests/                                # Unit tests
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## Limitations

| Limitation | Current State | Impact | Planned Solution |
|-----------|---------------|--------|-----------------|
| Kategori Terbatas | Hanya chair & car (2 kategori) | Kurang beragam | Tambahkan 10+ kategori dari ModelNet40 |
| Resolusi Grid | 48³ (110k poin) | Detail mesh terbatas | Tingkatkan ke 128³ dengan batching |
| Akurasi | 72% validation | Generasi kurang sempurna | Optimasi lebih lanjut (SIREN, data augmentation) |
| Training Time | ~5 jam di CPU | Lambat untuk iterasi | Gunakan GPU atau Colab |
| VAE Posterior | KL loss = 0.066 | Masih ada posterior collapse | Coba VAE dengan Normalizing Flow |
| Non-Watertight Mesh | 96% mesh non-watertight | Labeling kurang akurat | Perbaiki pipeline dengan SDF alternatif |
| Generasi Baru | Berbasis interpolasi latent codes | Kurang variasi | Implementasi VAE prior sampling murni |

## Roadmap

### Completed ✅

- ☑ Data pipeline (normalisasi, sampling, labeling)
- ☑ Occupancy Auto-Decoder (1.35M params, 72% accuracy)
- ☑ Beta-VAE (β=2.0, KL annealing)
- ☑ Marching Cubes + mesh cleanup
- ☑ Three.js viewer interaktif
- ☑ Generate shape on-demand
- ☑ End-to-end pipeline (latent → mesh → viewer)

### Planned 🔄

- □ Tambahan 8+ kategori dari ModelNet40
- □ Implementasi SIREN activation untuk detail lebih halus
- □ Resolusi grid 128³ dengan batching
- □ Chamfer distance evaluation
- □ Interpolation animation

### Future 🔮

- □ Conditional VAE (generate berdasarkan kategori)
- □ Diffusion model di latent space
- □ WebGL volume rendering (skip marching cubes)
- □ Mobile-friendly viewer

## Troubleshooting

### PostgreSQL Connection Refused

**Problem:** `psycopg2.OperationalError: connection refused`

**Why It Happens:** Docker PostgreSQL belum berjalan.

**Solution:**

```bash
docker compose up -d
docker compose ps
```

### Migration Error: ModuleNotFoundError

**Problem:** `ModuleNotFoundError: No module named 'shape_gen'`

**Why It Happens:** Package belum terinstall dalam mode editable.

**Solution:**

```bash
poetry install
export PYTHONPATH=$(pwd)/src  # Linux/Mac
set PYTHONPATH=C:\path\to\src # Windows
```

### Training: KeyError tensor(617)

**Problem:** `KeyError: tensor(617)` di training script

**Why It Happens:** shape_ids_batch adalah tensor, perlu .item() untuk dict key.

**Solution:** Sudah diperbaiki di `scripts/19_train_full_improved_fixed.py`.

### Viewer: 404 Not Found

**Problem:** Viewer tidak menampilkan mesh

**Why It Happens:** File .glb belum di-generate atau path salah.

**Solution:**

```bash
# Generate shapes dulu
python scripts/demo.py --generate

# Lalu start viewer
python scripts/demo.py --serve
```

### Out of Memory (OOM)

**Problem:** Training crash dengan CUDA OOM

**Why It Happens:** Batch size atau grid resolution terlalu besar untuk GPU.

**Solution:**

```python
# Kurangi parameter di config
POINTS_PER_BATCH = 4096  # dari 8192
BATCH_SIZE = 2           # dari 4
RESOLUTION = 32          # dari 48
```

## Contributing

### Development Guidelines

1. Fork repository
2. Create feature branch (`git checkout -b feature/amazing`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing`)
5. Open Pull Request

### Code Style

```bash
# Format code
poetry run black src/ scripts/

# Lint
poetry run ruff check src/

# Sort imports
poetry run isort src/
```

### Pre-commit Hooks

```bash
poetry run pre-commit install
poetry run pre-commit run --all-files
```

## License & Credits

### License

MIT License — lihat file LICENSE untuk detail.

### Author

Muhamad Syukron Zakka — https://github.com/Tricke2D

### Repository

GenerativeModel

### Dataset

ModelNet40 — Princeton University

### Acknowledgments

- PyTorch team for the deep learning framework
- Trimesh & mesh-to-sdf for 3D processing
- Three.js for WebGL rendering

## 📦 Download Checkpoint

File checkpoint yang sudah dilatih dapat diunduh dari Google Drive karena ukurannya yang besar.

### Link Download

[**Unduh Checkpoint (Google Drive)**](https://drive.google.com/drive/folders/1Rfv25ML8xg-AzxIsUj9WJTIz4ZfhQcWq?usp=sharing)

### Cara Instalasi

1. Buka link Google Drive di atas.
2. Download folder `checkpoints` (atau file `best_model_balanced.pt` di dalamnya).
3. Ekstrak dan pindahkan folder `checkpoints` ke root direktori proyek.
4. Pastikan struktur folder:
