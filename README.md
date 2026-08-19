# 3D Generative Shape Model

Neural Field-Based Shape Generation using Auto-Decoder + VAE.

## Fase 1: Data Pipeline & Occupancy Network Foundation

### Setup

```bash
# Install dependencies
poetry install

# Start PostgreSQL
docker compose up -d

# Run migrations
poetry run alembic upgrade head