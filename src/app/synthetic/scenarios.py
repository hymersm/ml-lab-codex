"""Scenario constants and helpers for synthetic auth behavior generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CountryProfile:
    code: str
    asn: int
    lat: float
    lon: float


COUNTRY_PROFILES: tuple[CountryProfile, ...] = (
    CountryProfile("US", 13335, 37.0902, -95.7129),
    CountryProfile("GB", 5089, 55.3781, -3.4360),
    CountryProfile("DE", 3320, 51.1657, 10.4515),
    CountryProfile("IN", 55836, 20.5937, 78.9629),
    CountryProfile("AU", 1221, -25.2744, 133.7751),
)

USER_AGENTS: tuple[str, ...] = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) Chrome/124.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/123.0",
    "Mozilla/5.0 (X11; Linux x86_64) Firefox/125.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) Safari/17.4",
)

HUMAN_SCOPES: tuple[tuple[str, ...], ...] = (
    ("openid", "profile"),
    ("openid", "profile", "email"),
    ("openid", "profile", "api.read"),
)

SERVICE_SCOPES: tuple[tuple[str, ...], ...] = (
    ("svc.read",),
    ("svc.read", "svc.write"),
    ("metrics.read",),
)

SENSITIVE_APPS: tuple[str, ...] = (
    "app-payroll",
    "app-admin",
    "app-finance",
)

DEFAULT_SCENARIO = "baseline_v1"
