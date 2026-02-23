"""Synthetic data generation and anomaly injection endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import AppServices, get_services
from app.api.schemas import GenerateRequest, GenerateResponse, InjectRequest, InjectResponse
from app.synthetic.generator import GenerateConfig, generate_events
from app.synthetic.injectors import inject

router = APIRouter(prefix="/synthetic", tags=["synthetic"])


def _now() -> datetime:
    return datetime.now(UTC)


@router.post("/generate", response_model=GenerateResponse)
def generate_synthetic(
    request: GenerateRequest,
    services: AppServices = Depends(get_services),
) -> GenerateResponse:
    dataset_id = str(uuid4())
    config = GenerateConfig(
        tenants=request.tenants,
        users_per_tenant=request.users_per_tenant,
        services_per_tenant=request.services_per_tenant,
        days=request.days,
        scenario=request.scenario,
        seed=request.seed,
    )

    events = generate_events(config)
    events_path = services.parquet.write_events(dataset_id, events)

    services.metadata.create_dataset(
        dataset_id,
        {
            "dataset_id": dataset_id,
            "seed": request.seed,
            "scenario": request.scenario,
            "config": request.model_dump(),
            "event_count": int(len(events)),
            "events_path": str(events_path),
            "created_at": _now(),
            "updated_at": _now(),
            "injections": [],
        },
    )

    return GenerateResponse(
        dataset_id=dataset_id,
        event_count=int(len(events)),
        events_path=str(events_path),
        seed=request.seed,
    )


@router.post("/inject", response_model=InjectResponse)
def inject_anomalies(
    request: InjectRequest,
    services: AppServices = Depends(get_services),
) -> InjectResponse:
    dataset = services.metadata.get_dataset(request.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")

    events = services.parquet.read_events(request.dataset_id)
    seed = request.seed if request.seed is not None else int(dataset.get("seed", 0)) + 1
    injected = inject(
        frame=events,
        injector_type=request.injector_type,
        params=request.params,
        seed=seed,
    )
    if injected.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Injector produced no events for this dataset",
        )

    events_path = services.parquet.append_events(request.dataset_id, injected)
    total_events = int(len(events) + len(injected))

    injection_id = str(uuid4())
    previous_injections = list(dataset.get("injections", []))
    previous_injections.append(
        {
            "injection_id": injection_id,
            "injector_type": request.injector_type,
            "params": request.params,
            "seed": seed,
            "added_events": int(len(injected)),
            "created_at": _now(),
        }
    )

    services.metadata.update_dataset(
        request.dataset_id,
        {
            "event_count": total_events,
            "events_path": str(events_path),
            "injections": previous_injections,
            "updated_at": _now(),
        },
    )

    return InjectResponse(
        dataset_id=request.dataset_id,
        injection_id=injection_id,
        added_events=int(len(injected)),
        total_events=total_events,
    )
