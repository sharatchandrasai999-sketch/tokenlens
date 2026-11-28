"""Runtime configuration. One source of truth; env-overridable.

Every threshold the guard, cache, router, and verifier use lives here,
so a benchmark run can pin the exact config that produced its numbers.
Existing behaviour is unchanged: empty values fall back to the same
defaults the modules already used.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TOKENLENS_", extra="ignore")

    # Pricing / ledger paths. Empty = the existing auto-discovery.
    prices_path: str = ""
    ledger_path: str = ""

    # Budget guard defaults (None = no limit, as today).
    default_model: str = "claude-sonnet"
    per_request_limit: float | None = None
    daily_limit: float | None = None

    # Semantic cache.
    cache_threshold: float = 0.92
    # Similarities in [threshold - band, threshold) are ambiguous: close
    # enough to worry about, not close enough to trust. Phase 3 routes
    # those to NEEDS_HUMAN_REVIEW instead of serving or rejecting.
    ambiguous_band: float = 0.05
    cache_ttl_seconds: float | None = None

    # Complexity router thresholds (score 0..1).
    complexity_mid_threshold: float = 0.4
    complexity_high_threshold: float = 0.7

    # API persistence (Phase 5). SQLite file; Postgres is a one-file
    # swap in store.py (see ADR-009).
    database_path: str = "data/tokenlens.db"

    # Verification.
    cost_tolerance_usd: float = 0.01
    approx_token_tolerance: float = 0.15

    # Infra / telemetry.
    log_level: str = "INFO"


settings = Settings()
