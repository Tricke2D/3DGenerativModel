"""Save latent codes from checkpoint to database."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository
from shape_gen.db.models import LatentShapeCode, ShapeObject
from sqlalchemy import and_


def main():
    print("🚀 SAVING LATENT CODES FROM CHECKPOINT TO DATABASE")
    print("=" * 70)

    # Load checkpoint
    checkpoint_path = Path("checkpoints/best_model_balanced.pt")
    if not checkpoint_path.exists():
        checkpoint_path = Path("checkpoints/best_model.pt")
        if not checkpoint_path.exists():
            print("❌ No checkpoint found!")
            return

    print(f"📁 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Check latent codes in checkpoint
    if 'latent_state' not in checkpoint:
        print("❌ No latent codes in checkpoint!")
        return

    latent_codes = checkpoint['latent_state']['weight']
    n_shapes = latent_codes.shape[0]
    latent_dim = latent_codes.shape[1]

    print(f"✅ Found {n_shapes} latent codes (dim={latent_dim})")

    # Get shape IDs from database
    with get_session() as session:
        # Get all shape IDs
        shapes = session.query(ShapeObject).order_by(ShapeObject.id).all()

        if len(shapes) != n_shapes:
            print(f"⚠️ Mismatch: Checkpoint has {n_shapes}, database has {len(shapes)}")
            print(f"   Using {min(n_shapes, len(shapes))} shapes")
            n_shapes = min(n_shapes, len(shapes))

        print("\n📊 Saving latent codes to database...")

        # Save each latent code
        repo = ShapeRepository(session)
        saved_count = 0

        for i, shape in enumerate(shapes[:n_shapes]):
            latent_vec = latent_codes[i].detach().cpu().numpy().tolist()

            # Check if already exists
            existing = session.query(LatentShapeCode).filter(
                LatentShapeCode.shape_id == shape.id
            ).first()

            if existing:
                # Update
                existing.latent_vector = latent_vec
                existing.encoder_version = "auto_decoder_v1_final"
            else:
                # Insert
                new_code = LatentShapeCode(
                    shape_id=shape.id,
                    latent_vector=latent_vec,
                    encoder_version="auto_decoder_v1_final",
                )
                session.add(new_code)

            saved_count += 1
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{n_shapes}")

        session.commit()
        print(f"✅ Saved {saved_count} latent codes to database!")

        # Verify
        count = session.query(LatentShapeCode).count()
        print(f"📊 Total latent codes in database: {count}")

        # Show sample
        sample = session.query(LatentShapeCode).first()
        if sample:
            print(f"📊 Sample latent code (shape_id={sample.shape_id}):")
            print(f"  Vector: {sample.latent_vector[:5]}...")
            print(f"  Dimension: {len(sample.latent_vector)}")

    print("\n✅ Done!")


if __name__ == "__main__":
    main()