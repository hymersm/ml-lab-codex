"""Runtime configuration for the auth shape lab application."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    model_config = ConfigDict(frozen=True)

    app_name: str = "auth-shape-lab"
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "lab"
    data_dir: Path = Path("data")
    log_level: str = "INFO"
    default_seed: int = 42

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from environment variables with stable defaults."""

        return cls(
            app_name=os.getenv("APP_NAME", "auth-shape-lab"),
            mongo_uri=os.getenv("MONGO_URI", "mongodb://localhost:27017"),
            mongo_db=os.getenv("MONGO_DB", "lab"),
            data_dir=Path(os.getenv("DATA_DIR", "data")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            default_seed=int(os.getenv("DEFAULT_SEED", "42")),
        )

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def events_dir(self) -> Path:
        return self.data_dir / "events"

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def scored_dir(self) -> Path:
        return self.data_dir / "scored"

    def ensure_dirs(self) -> None:
        """Create local filesystem paths required by parquet/joblib storage."""

        for path in (self.data_dir, self.models_dir, self.events_dir, self.features_dir, self.scored_dir):
            path.mkdir(parents=True, exist_ok=True)
