from typing import List, Tuple
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    LLM_API_KEYS: str = "mock-key-1,mock-key-2"
    LLM_MODEL: str = "groq/openai/gpt-oss-120b"
    FALLBACK_MODEL: str = "groq/qwen/qwen3.8-27b"
    LLM_TIMEOUT_SECONDS: float = 12.0
    MAX_TICK_CONCURRENCY: int = 6

    TEAM_NAME: str = "Rishit Rana"
    TEAM_MEMBERS: str = "Rishit Rana"
    CONTACT_EMAIL: str = "rishit.rana.ug23@nsut.ac.in"
    BOT_VERSION: str = "1.0.0"
    APPROACH: str = (
        "4-context grounded LLM composer with trigger triage, category voice guardrails, "
        "multi-key failover, and deterministic multi-turn state machine"
    )

    @property
    def key_pool(self) -> List[Tuple[str, str]]:
        keys = [k.strip() for k in self.LLM_API_KEYS.split(",") if k.strip()]
        return [(f"key_{i + 1}", k) for i, k in enumerate(keys)]

    @property
    def team_members_list(self) -> List[str]:
        return [m.strip() for m in self.TEAM_MEMBERS.split(",") if m.strip()]


settings = Settings()
