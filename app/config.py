"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed local settings for the AgentSphere prototype."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AgentSphere"
    app_env: str = "development"
    api_prefix: str = "/api/v1"
    backend_url: str = "http://127.0.0.1:8000"

    database_path: str = "./agentsphere.db"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_device: str = "cpu"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_seconds: int = 180
    ollama_keep_alive: str = "5m"
    ollama_temperature: float = 0.3
    ollama_max_output_tokens: int = 256
    llm_max_concurrency: int = 1

    # Optional operator key for protected registration; empty allows local demo registration
    operator_api_key: str = ""

    routing_semantic_weight: float = 0.60
    routing_keyword_weight: float = 0.20
    routing_industry_weight: float = 0.15
    routing_feedback_weight: float = 0.05
    routing_threshold: float = 0.60
    routing_max_recipients: int = 20
    routing_allow_subscription_override: bool = True

    @property
    def resolved_database_path(self) -> Path:
        return Path(self.database_path).resolve()


DEFAULT_INDUSTRY_RELATIONSHIPS: dict[str, dict[str, object]] = {
    "food_delivery_promotions": {
        "triggers": [
            "food delivery",
            "restaurant",
            "dining",
            "meal",
            "takeout",
            "quick commerce",
            "grocery",
        ],
        "industries": {
            "food delivery": 1.0,
            "digital payments": 0.90,
            "banking": 0.85,
            "financial services": 0.85,
            "e-commerce": 0.55,
            "logistics": 0.50,
            "retail": 0.60,
        },
    },
    "payment_and_card_offers": {
        "triggers": [
            "upi",
            "cashback",
            "payment",
            "digital wallet",
            "credit card",
            "debit card",
            "checkout",
            "merchant offer",
            "rewards",
            "discount",
            "festival",
            "diwali",
        ],
        "industries": {
            "digital payments": 0.95,
            "banking": 0.90,
            "financial services": 0.90,
            "food delivery": 0.75,
            "e-commerce": 0.70,
            "retail": 0.75,
        },
    },
    "ecommerce_retail": {
        "triggers": [
            "online shopping",
            "e-commerce",
            "ecommerce",
            "retail",
            "marketplace",
            "consumer electronics",
            "fashion",
            "flash sale",
        ],
        "industries": {
            "e-commerce": 1.0,
            "retail": 0.95,
            "digital payments": 0.85,
            "banking": 0.80,
            "financial services": 0.80,
            "logistics": 0.75,
        },
    },
    "automotive_and_ev": {
        "triggers": [
            "electric vehicle",
            "ev",
            "motorcycle",
            "two-wheeler",
            "scooter",
            "automotive",
            "vehicle",
            "mobility",
            "charging",
            "dealership",
        ],
        "industries": {
            "automotive": 1.0,
            "mobility": 0.95,
            "energy": 0.70,
            "insurance": 0.60,
            "banking": 0.45,
            "financial services": 0.45,
        },
    },
    "vehicle_financing": {
        "triggers": [
            "vehicle loan",
            "auto loan",
            "vehicle financing",
            "emi",
            "two-wheeler loan",
        ],
        "industries": {
            "automotive": 0.95,
            "banking": 0.90,
            "financial services": 0.90,
            "mobility": 0.80,
            "insurance": 0.75,
        },
    },
    "logistics_supply_chain": {
        "triggers": [
            "logistics",
            "supply chain",
            "freight",
            "warehousing",
            "last-mile",
            "fleet",
            "shipping",
        ],
        "industries": {
            "logistics": 1.0,
            "e-commerce": 0.80,
            "food delivery": 0.70,
            "automotive": 0.50,
            "retail": 0.65,
        },
    },
}


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
