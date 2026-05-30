"""Application settings loaded from environment / .env via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # === AI (Gemini) ===
    google_api_key: SecretStr = SecretStr("")
    gemini_model_reasoning: str = "gemini-2.5-pro"
    gemini_model_extraction: str = "gemini-2.5-flash"

    # === Data Sources ===
    fred_api_key: SecretStr = SecretStr("")
    fmp_api_key: SecretStr = SecretStr("")
    newsapi_key: SecretStr = SecretStr("")
    alpha_vantage_key: SecretStr = SecretStr("")
    glassnode_api_key: SecretStr = SecretStr("")
    # SEC EDGAR requires a descriptive User-Agent with contact info on every
    # request (https://www.sec.gov/os/webmaster-faq#developers). Override via
    # SEC_EDGAR_USER_AGENT with your own email before hitting the live API.
    sec_edgar_user_agent: str = "investment-engine/1.0 (contact: set-SEC_EDGAR_USER_AGENT)"
    # ISM Manufacturing PMI (SPEC §5, Layer 1 weight 0.15). Not available on
    # FRED (discontinued for licensing) nor FMP's current API, so it's entered
    # manually each month from ismworld.org. Leave unset → Layer 1 renormalizes
    # the surviving 5 signals. Set ISM_PMI_MANUAL=48.7 (the headline index).
    ism_pmi_manual: float | None = None

    # === Database ===
    database_url: str = (
        "postgresql+asyncpg://investment:investment@localhost:5432/investment_engine"
    )
    database_url_sync: str = "postgresql://investment:investment@localhost:5432/investment_engine"

    # === Cache ===
    cache_dir: str = "./cache"
    redis_url: str | None = None

    # === File-backed state (outcomes JSONL, portfolio JSON, etc.) ===
    outcomes_base_dir: str = "./.data"

    # === Alerts ===
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_id: str = ""
    alerts_dedup_window_hours: int = 24

    # === Watchlist scheduler ===
    # Pre-market US weekdays by default — configurable so backtest /
    # off-hours runs can re-time without code edits.
    watchlist_cron_day_of_week: str = "mon-fri"
    watchlist_cron_hour: int = 7
    watchlist_cron_minute: int = 0
    watchlist_cron_timezone: str = "America/New_York"

    # === App ===
    app_env: str = "dev"
    log_level: str = "INFO"
    timezone: str = "America/Santiago"

    # === Risk Management (SPEC §11) ===
    max_position_pct: float = 10.0
    max_sector_pct: float = 30.0
    max_correlated_pct: float = 40.0
    min_cash_pct: float = 10.0
    stop_loss_pct: float = -15.0

    # === Universe (comma-separated) ===
    tier_1_tickers: str = "MSFT,TSM,SPY,MELI,BRK.B,COST"
    tier_2_tickers: str = "NU,VIST,NVDA,GOOGL,V,LLY,XLE"
    etf_tickers: str = "SPY,XLE"
    small_cap_exceptions: str = "VIST"
    short_history_flag: str = "NU"

    @staticmethod
    def _split(csv: str) -> list[str]:
        return [t.strip() for t in csv.split(",") if t.strip()]

    @property
    def tier_1_list(self) -> list[str]:
        return self._split(self.tier_1_tickers)

    @property
    def tier_2_list(self) -> list[str]:
        return self._split(self.tier_2_tickers)

    @property
    def etf_list(self) -> list[str]:
        return self._split(self.etf_tickers)

    @property
    def small_cap_list(self) -> list[str]:
        return self._split(self.small_cap_exceptions)

    @property
    def short_history_list(self) -> list[str]:
        return self._split(self.short_history_flag)

    @property
    def watchlist(self) -> list[str]:
        return self.tier_1_list + self.tier_2_list


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
