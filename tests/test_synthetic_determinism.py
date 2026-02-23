"""Determinism tests for synthetic generation."""

from __future__ import annotations

from app.synthetic.generator import GenerateConfig, generate_events


def test_synthetic_generation_is_deterministic_with_same_seed() -> None:
    config = GenerateConfig(
        tenants=1,
        users_per_tenant=8,
        services_per_tenant=3,
        days=4,
        scenario="baseline_v1",
        seed=77,
    )

    first = generate_events(config)
    second = generate_events(config)

    assert len(first) > 0
    assert first.equals(second)


def test_synthetic_generation_changes_with_different_seed() -> None:
    cfg_a = GenerateConfig(tenants=1, users_per_tenant=8, services_per_tenant=3, days=4, seed=77)
    cfg_b = GenerateConfig(tenants=1, users_per_tenant=8, services_per_tenant=3, days=4, seed=78)

    first = generate_events(cfg_a)
    second = generate_events(cfg_b)

    assert not first.equals(second)
