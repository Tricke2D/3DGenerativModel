"""SQLAlchemy ORM models for shape generation database."""
from datetime import datetime
from sqlalchemy import String, Integer, SmallInteger, ForeignKey, Boolean, ARRAY, Float
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    pass


class ShapeObject(Base):
    """One row = one normalized 3D mesh."""
    __tablename__ = "shape_objects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    category: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    mesh_file_path: Mapped[str] = mapped_column(String, nullable=False)
    num_vertices: Mapped[int] = mapped_column(Integer, nullable=False)
    is_watertight: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    sampled_points: Mapped[list["SampledPoint"]] = relationship(
        back_populates="shape", cascade="all, delete-orphan"
    )


class SampledPoint(Base):
    """3D sampled points with occupancy labels."""
    __tablename__ = "sampled_points"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    shape_id: Mapped[int] = mapped_column(ForeignKey("shape_objects.id", ondelete="CASCADE"))
    xyz_coordinate: Mapped[list[float]] = mapped_column(ARRAY(Float), nullable=False)
    occupancy_label: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # 1=INSIDE, 0=OUTSIDE
    sampling_strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    shape: Mapped["ShapeObject"] = relationship(back_populates="sampled_points")


class LatentShapeCode(Base):
    """Latent code per shape from auto-decoder training."""
    __tablename__ = "latent_shape_codes"

    shape_id: Mapped[int] = mapped_column(
        ForeignKey("shape_objects.id", ondelete="CASCADE"), primary_key=True
    )
    latent_vector: Mapped[list[float]] = mapped_column(ARRAY(Float), nullable=False)
    encoder_version: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now())


class GeneratedShape(Base):
    """Generated shapes (for Phase 3)."""
    __tablename__ = "generated_shapes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    latent_vector_source: Mapped[str] = mapped_column(String(16), nullable=False)
    mesh_output_path: Mapped[str] = mapped_column(String, nullable=False)
    generation_time_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())