"""Repository for SampledPoint bulk insertion."""
import io
import numpy as np
from sqlalchemy.orm import Session


class SampledPointRepository:
    def __init__(self, session: Session):
        self.session = session

    def bulk_insert_points(
            self,
            shape_id: int,
            points: np.ndarray,
            labels: np.ndarray,
            strategy: str,
            batch_size: int = 10000,
    ) -> None:
        """
        Bulk insert points using PostgreSQL COPY.

        Args:
            shape_id: ID of the shape
            points: Array of shape (N, 3)
            labels: Array of shape (N,) with 0/1
            strategy: Sampling strategy name
            batch_size: Number of points per batch
        """
        total_points = len(points)
        print(f"  Inserting {total_points} points for shape {shape_id}...")

        raw_conn = self.session.connection().connection
        cursor = raw_conn.cursor()

        # Process in batches to avoid memory issues
        for start_idx in range(0, total_points, batch_size):
            end_idx = min(start_idx + batch_size, total_points)
            batch_points = points[start_idx:end_idx]
            batch_labels = labels[start_idx:end_idx]

            buffer = io.StringIO()
            for (x, y, z), label in zip(batch_points, batch_labels):
                # Format: shape_id, {x,y,z}, label, strategy
                buffer.write(f"{shape_id}\t{{{x:.6f},{y:.6f},{z:.6f}}}\t{label}\t{strategy}\n")

            buffer.seek(0)
            cursor.copy_expert(
                "COPY sampled_points (shape_id, xyz_coordinate, occupancy_label, sampling_strategy) "
                "FROM STDIN WITH (FORMAT text)",
                buffer,
            )
            buffer.close()

        self.session.commit()
        print(f"  ✅ Inserted {total_points} points")