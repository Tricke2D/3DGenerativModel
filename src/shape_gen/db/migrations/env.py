from logging.config import fileConfig
from sqlalchemy import engine_from_config
from sqlalchemy import pool
from alembic import context
import sys
import os
from pathlib import Path

# ================================================
# TAMBAHKAN PATH SRC KE sys.path (MENGGUNAKAN PATH ABSOLUT)
# ================================================
# Dapatkan path absolut ke folder src
# File ini ada di: src/shape_gen/db/migrations/env.py
# Maka src_path = 4 levels up -> src
project_root = Path(__file__).resolve().parent.parent.parent.parent
src_path = project_root / "src"
src_path_str = str(src_path)

print(f"Project root: {project_root}")
print(f"Adding to sys.path: {src_path_str}")

if src_path_str not in sys.path:
    sys.path.insert(0, src_path_str)

# ================================================
# IMPORT MODELS DAN SESSION
# ================================================
try:
    from shape_gen.db.models import Base
    from shape_gen.db.session import DATABASE_URL
    print("✅ Import shape_gen berhasil")
except ImportError as e:
    print(f"❌ Import gagal: {e}")
    print(f"sys.path: {sys.path}")
    raise

# ================================================
# KONFIGURASI ALEMBIC
# ================================================
config = context.config
config.set_main_option("sqlalchemy.url", DATABASE_URL)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()