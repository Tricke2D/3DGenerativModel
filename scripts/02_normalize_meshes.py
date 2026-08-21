"""Script to normalize all meshes and insert into database."""
import sys
from pathlib import Path

# Tambahkan src ke path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shape_gen.data.mesh_loader import load_and_normalize_mesh, check_watertight
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository

# Konfigurasi
RAW_DATASET_DIR = Path("data/raw/ModelNet40/ModelNet40")
NORMALIZED_DIR = Path("data/normalized")
CATEGORIES = ["chair", "car"]


def main():
    print("🚀 Starting mesh normalization pipeline...")
    print(f"📁 Raw dataset: {RAW_DATASET_DIR}")
    print(f"📁 Normalized output: {NORMALIZED_DIR}")
    print(f"📁 Categories: {CATEGORIES}")

    # Buat folder output
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

    # Hitung statistik
    total_meshes = 0
    watertight_count = 0
    errors = []

    with get_session() as session:
        repo = ShapeRepository(session)

        for category in CATEGORIES:
            category_dir = RAW_DATASET_DIR / category
            if not category_dir.exists():
                print(f"⚠️ Warning: {category_dir} not found, skipping...")
                continue

            print(f"\n📂 Processing category: {category}")

            # Cari file .off di semua subfolder (train, test, dll)
            mesh_files = list(category_dir.glob("**/*.off"))
            print(f"   Found {len(mesh_files)} .off files")

            for idx, mesh_file in enumerate(mesh_files):
                try:
                    print(f"  [{idx+1}/{len(mesh_files)}] Processing: {mesh_file.relative_to(category_dir)}")

                    # Load dan normalisasi
                    mesh = load_and_normalize_mesh(mesh_file)
                    is_watertight = check_watertight(mesh)

                    if is_watertight:
                        watertight_count += 1

                    # Save normalized mesh dengan struktur folder yang sama
                    relative_path = mesh_file.relative_to(RAW_DATASET_DIR)
                    out_path = NORMALIZED_DIR / relative_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    mesh.export(out_path)

                    # Insert ke database
                    repo.create_shape(
                        category=category,
                        mesh_file_path=str(out_path),
                        num_vertices=len(mesh.vertices),
                        is_watertight=is_watertight,
                    )

                    total_meshes += 1
                    print(f"    ✅ Saved (vertices: {len(mesh.vertices)}, watertight: {is_watertight})")

                except Exception as e:
                    error_msg = f"{mesh_file.name}: {str(e)}"
                    errors.append(error_msg)
                    print(f"    ❌ Error: {e}")

        # Commit semua perubahan
        session.commit()

    # Print summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print(f"  Total meshes processed: {total_meshes}")
    if total_meshes > 0:
        print(f"  Watertight: {watertight_count} ({watertight_count/total_meshes*100:.1f}%)")
        print(f"  Non-watertight: {total_meshes - watertight_count}")
    else:
        print("  No meshes processed")
    if errors:
        print(f"\n  ⚠️ Errors ({len(errors)}):")
        for err in errors[:5]:  # Tampilkan 5 error pertama
            print(f"    - {err}")
    print("=" * 60)
    print("✅ Normalization complete!")


if __name__ == "__main__":
    main()