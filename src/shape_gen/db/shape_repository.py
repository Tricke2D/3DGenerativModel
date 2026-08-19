"""Repository for ShapeObject CRUD operations."""
from sqlalchemy.orm import Session
from shape_gen.db.models import ShapeObject, LatentShapeCode


class ShapeRepository:
    def __init__(self, session: Session):
        self.session = session

    def create_shape(
        self,
        category: str,
        mesh_file_path: str,
        num_vertices: int,
        is_watertight: bool = False,
    ) -> ShapeObject:
        shape = ShapeObject(
            category=category,
            mesh_file_path=mesh_file_path,
            num_vertices=num_vertices,
            is_watertight=is_watertight,
        )
        self.session.add(shape)
        self.session.flush()
        return shape

    def get_all_shape_ids(self) -> list[int]:
        return [s.id for s in self.session.query(ShapeObject.id).all()]

    def get_shape_by_id(self, shape_id: int) -> ShapeObject | None:
        return self.session.query(ShapeObject).filter(ShapeObject.id == shape_id).first()

    def get_shapes_by_category(self, category: str) -> list[ShapeObject]:
        return self.session.query(ShapeObject).filter(ShapeObject.category == category).all()

    def upsert_latent_code(self, shape_id: int, latent_vector: list[float], version: str) -> None:
        existing = self.session.query(LatentShapeCode).filter(LatentShapeCode.shape_id == shape_id).first()
        if existing:
            existing.latent_vector = latent_vector
            existing.encoder_version = version
        else:
            new_code = LatentShapeCode(
                shape_id=shape_id,
                latent_vector=latent_vector,
                encoder_version=version,
            )
            self.session.add(new_code)