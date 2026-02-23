"""MongoDB repositories for lab metadata and analyst feedback."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pymongo.collection import Collection


def _now() -> datetime:
    return datetime.now(UTC)


def _strip(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    out = dict(doc)
    out.pop("_id", None)
    return out


class MongoMetadataRepository:
    """Metadata persistence layer using Mongo collections only."""

    def __init__(self, client: Any, db_name: str) -> None:
        self._db = client[db_name]

    @staticmethod
    def _upsert(collection: Collection[Any], doc_id: str, payload: dict[str, Any]) -> None:
        collection.replace_one({"_id": doc_id}, {"_id": doc_id, **payload}, upsert=True)

    @staticmethod
    def _insert(collection: Collection[Any], doc_id: str, payload: dict[str, Any]) -> None:
        collection.insert_one({"_id": doc_id, **payload})

    def create_dataset(self, dataset_id: str, payload: dict[str, Any]) -> None:
        self._upsert(self._db.datasets, dataset_id, payload)

    def update_dataset(self, dataset_id: str, updates: dict[str, Any]) -> None:
        self._db.datasets.update_one({"_id": dataset_id}, {"$set": updates})

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        return _strip(self._db.datasets.find_one({"_id": dataset_id}))

    def create_feature_set(self, feature_set_id: str, payload: dict[str, Any]) -> None:
        self._upsert(self._db.feature_sets, feature_set_id, payload)

    def get_feature_set(self, feature_set_id: str) -> dict[str, Any] | None:
        return _strip(self._db.feature_sets.find_one({"_id": feature_set_id}))

    def latest_feature_set(self) -> dict[str, Any] | None:
        doc = self._db.feature_sets.find_one(sort=[("created_at", -1)])
        return _strip(doc)

    def create_model(self, model_id: str, payload: dict[str, Any]) -> None:
        self._upsert(self._db.models, model_id, payload)

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        return _strip(self._db.models.find_one({"_id": model_id}))

    def create_run(self, run_id: str, payload: dict[str, Any]) -> None:
        self._upsert(self._db.runs, run_id, payload)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return _strip(self._db.runs.find_one({"_id": run_id}))

    def update_run(self, run_id: str, updates: dict[str, Any]) -> None:
        self._db.runs.update_one({"_id": run_id}, {"$set": updates})

    def upsert_labels(
        self,
        run_id: str,
        window_ids: list[str],
        label: str,
        comment: str | None,
    ) -> None:
        now = _now()
        for window_id in window_ids:
            label_id = f"{run_id}:{window_id}"
            payload = {
                "run_id": run_id,
                "window_id": window_id,
                "label": label,
                "comment": comment,
                "updated_at": now,
            }
            self._upsert(self._db.labels, label_id, payload)

    def get_labels_for_run(self, run_id: str) -> dict[str, dict[str, Any]]:
        output: dict[str, dict[str, Any]] = {}
        for doc in self._db.labels.find({"run_id": run_id}):
            clean = _strip(doc)
            if clean is not None:
                output[clean["window_id"]] = clean
        return output

    def get_label_counts(self, run_id: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        pipeline = [
            {"$match": {"run_id": run_id}},
            {"$group": {"_id": "$label", "count": {"$sum": 1}}},
        ]
        for row in self._db.labels.aggregate(pipeline):
            counts[str(row["_id"])] = int(row["count"])
        return counts

    def create_promotion(self, promotion_id: str, payload: dict[str, Any]) -> None:
        self._insert(self._db.promotions, promotion_id, payload)

    def list_accepted_windows(self, model_id: str) -> list[str]:
        docs = self._db.promotions.find({"new_model_parent_id": model_id})
        out: list[str] = []
        for doc in docs:
            out.extend(doc.get("window_ids", []))
        return sorted(set(out))

    def health_ping(self) -> bool:
        self._db.command("ping")
        return True

    def now(self) -> datetime:
        return _now()
