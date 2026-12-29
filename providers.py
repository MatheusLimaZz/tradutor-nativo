"""OpenAI-compatible provider profiles management and secure credential storage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from typing import Any, Optional

from app_paths import get_providers_path

try:
    import keyring
except Exception:
    keyring = None

PROVIDERS_PATH = get_providers_path()
KEYRING_SERVICE = "TradutorNativo"


@dataclass
class ProviderProfile:
    id: str
    name: str
    base_url: str
    model: str
    cache_namespace: str
    workers: int = 1
    max_batch_chars: int = 2800
    max_batch_items: int = 16
    temperature: float = 0.2
    timeout: int = 180
    is_custom: bool = False
    compact_format: bool = False
    reasoning_effort: str = ""

    def get_api_key(self) -> str:
        if not keyring:
            return ""
        try:
            return keyring.get_password(KEYRING_SERVICE, f"profile_{self.id}") or ""
        except Exception:
            return ""

    def set_api_key(self, key: str) -> None:
        if not keyring:
            return
        try:
            clean_key = (key or "").strip()
            if clean_key:
                keyring.set_password(KEYRING_SERVICE, f"profile_{self.id}", clean_key)
            else:
                try:
                    keyring.delete_password(KEYRING_SERVICE, f"profile_{self.id}")
                except Exception:
                    pass
        except Exception:
            pass

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProviderProfile":
        return cls(
            id=data.get("id", "custom").strip(),
            name=data.get("name", "Custom").strip(),
            base_url=data.get("base_url", "http://localhost:11434/v1").strip(),
            model=data.get("model", "").strip().removeprefix("models/"),
            cache_namespace=data.get("cache_namespace", "openai").strip(),
            workers=max(1, int(data.get("workers", 1))),
            max_batch_chars=int(data.get("max_batch_chars", 2800)),
            max_batch_items=int(data.get("max_batch_items", 16)),
            temperature=float(data.get("temperature", 0.2)),
            timeout=int(data.get("timeout", 180)),
            is_custom=bool(data.get("is_custom", False)),
            compact_format=bool(data.get("compact_format", False)),
            reasoning_effort=(data.get("reasoning_effort") or "").strip().lower(),
        )


DEFAULT_PROFILES: list[ProviderProfile] = [
    ProviderProfile(
        id="ollama_local",
        name="Ollama Local (v1)",
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        cache_namespace="ollama",
        workers=1,
        max_batch_chars=3200,
        max_batch_items=20,
        compact_format=True,
    ),
    ProviderProfile(
        id="lmstudio_local",
        name="LM Studio Local (v1)",
        base_url="http://localhost:1234/v1",
        model="local-model",
        cache_namespace="lmstudio",
        workers=1,
        max_batch_chars=3200,
        max_batch_items=20,
        compact_format=True,
    ),
    ProviderProfile(
        id="llamacpp_local",
        name="llama.cpp / llama-server (RTX Rápido :8080)",
        base_url="http://localhost:8080/v1",
        model="local-model",
        cache_namespace="llamacpp",
        workers=2,
        max_batch_chars=3600,
        max_batch_items=20,
        compact_format=True,
    ),
    ProviderProfile(
        id="gemini_flash",
        name="Google Gemini Flash (Nuvem /v1)",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        cache_namespace="openai:gemini-flash",
        workers=3,
        max_batch_chars=7000,
        max_batch_items=25,
        compact_format=True,
        reasoning_effort="none",
    ),
    ProviderProfile(
        id="gemini_flash_lite",
        name="Google Gemini Flash-Lite (Tier Gratuito /v1)",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-3.5-flash-lite",
        cache_namespace="openai:gemini-flash-lite",
        workers=3,
        max_batch_chars=7000,
        max_batch_items=25,
        compact_format=True,
        reasoning_effort="none",
    ),
    ProviderProfile(
        id="groq",
        name="Groq Cloud (Nuvem /v1)",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        cache_namespace="openai:groq",
        workers=3,
        max_batch_chars=6000,
        max_batch_items=30,
        compact_format=True,
    ),
    ProviderProfile(
        id="openrouter",
        name="OpenRouter (Universal /v1)",
        base_url="https://openrouter.ai/api/v1",
        model="google/gemini-2.0-flash-001",
        cache_namespace="openai:openrouter",
        workers=4,
        max_batch_chars=10000,
        max_batch_items=40,
        compact_format=True,
    ),
    ProviderProfile(
        id="custom",
        name="Personalizado / Outro Servidor (/v1)",
        base_url="http://localhost:8080/v1",
        model="default",
        cache_namespace="openai:custom",
        workers=1,
        max_batch_chars=4000,
        max_batch_items=24,
        is_custom=True,
        compact_format=False,
    ),
]


def load_profiles() -> list[ProviderProfile]:
    """Load profiles from providers.json, merging with defaults. Never reads keys from JSON."""
    profiles_by_id = {p.id: ProviderProfile(**asdict(p)) for p in DEFAULT_PROFILES}

    if os.path.exists(PROVIDERS_PATH):
        try:
            with open(PROVIDERS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, list):
                for item in saved:
                    if isinstance(item, dict) and "id" in item:
                        prof = ProviderProfile.from_dict(item)
                        profiles_by_id[prof.id] = prof
        except Exception:
            pass

    return list(profiles_by_id.values())


def save_profiles(profiles: list[ProviderProfile]) -> None:
    """Save profiles to providers.json without any sensitive keys."""
    try:
        data = [p.to_dict() for p in profiles]
        with open(PROVIDERS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def get_profile_by_id(profile_id: str) -> Optional[ProviderProfile]:
    for p in load_profiles():
        if p.id == profile_id:
            return p
    return None


def reset_default_profiles() -> list[ProviderProfile]:
    """Reset providers.json to DEFAULT_PROFILES and return them."""
    save_profiles(DEFAULT_PROFILES)
    return load_profiles()


def is_ollama_profile(profile: Optional[ProviderProfile]) -> bool:
    """Return True if profile points to a local/native Ollama instance."""
    if profile is None:
        return False
    url = (profile.base_url or "").lower()
    return (
        profile.id == "ollama_local"
        or profile.cache_namespace == "ollama"
        or ":11434" in url
    )


def is_local_profile(profile: Optional[ProviderProfile]) -> bool:
    """Return True if profile represents a locally hosted model server."""
    if profile is None:
        return False
    url = (profile.base_url or "").lower()
    return (
        is_ollama_profile(profile)
        or profile.id == "lmstudio_local"
        or profile.cache_namespace == "lmstudio"
        or "localhost" in url
        or "127.0.0.1" in url
    )


def get_profile_models(profile: Optional[ProviderProfile]) -> list[str]:
    """Query models currently exposed by a local or remote provider profile."""
    if profile is None:
        return []
    import requests
    if is_ollama_profile(profile):
        base = (profile.base_url or "http://localhost:11434").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        try:
            resp = requests.get(f"{base}/api/tags", timeout=3)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", []) if isinstance(m, dict) and "name" in m]
        except Exception:
            return []
    v1 = (profile.base_url or "http://localhost:1234/v1").strip().rstrip("/")
    if not v1.endswith("/openai") and not v1.endswith("/v1"):
        v1 = f"{v1}/v1"
    headers = {"Content-Type": "application/json"}
    key = profile.get_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        resp = requests.get(f"{v1}/models", headers=headers, timeout=3)
        resp.raise_for_status()
        return [
            m["id"].removeprefix("models/")
            for m in resp.json().get("data", [])
            if isinstance(m, dict) and "id" in m
        ]
    except Exception:
        return []


def discover_local_servers(
    ollama_url: str = "http://localhost:11434",
    lmstudio_url: str = "http://localhost:1234",
) -> dict[str, Any]:
    """Probe Ollama, LM Studio, and common local /v1 server ports in parallel."""
    import concurrent.futures
    import requests

    ol_base = (ollama_url or "http://localhost:11434").strip().rstrip("/")
    if ol_base.endswith("/v1"):
        ol_base = ol_base[:-3]
    lm_base = (lmstudio_url or "http://localhost:1234").strip().rstrip("/")
    lm_v1 = lm_base if lm_base.endswith("/v1") else f"{lm_base}/v1"

    def _probe_ollama() -> dict[str, Any]:
        try:
            resp = requests.get(f"{ol_base}/api/tags", timeout=2)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", []) if isinstance(m, dict) and "name" in m]
            return {"online": True, "models": models, "error": None, "url": ol_base}
        except Exception as exc:
            return {"online": False, "models": [], "error": str(exc), "url": ol_base}

    def _probe_lmstudio() -> dict[str, Any]:
        try:
            resp = requests.get(f"{lm_v1}/models", timeout=2)
            resp.raise_for_status()
            models = [m["id"] for m in resp.json().get("data", []) if isinstance(m, dict) and "id" in m]
            return {"online": True, "models": models, "error": None, "url": lm_base}
        except Exception as exc:
            return {"online": False, "models": [], "error": str(exc), "url": lm_base}

    def _test_port(port: int) -> Optional[int]:
        try:
            resp = requests.get(f"http://localhost:{port}/v1/models", timeout=0.25)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "data" in data:
                    return port
        except Exception:
            pass
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fut_ol = ex.submit(_probe_ollama)
        fut_lm = ex.submit(_probe_lmstudio)
        fut_ports = {ex.submit(_test_port, p): p for p in (11434, 1234, 8080, 1337)}
        ollama_info = fut_ol.result()
        lmstudio_info = fut_lm.result()
        discovered_ports = sorted(
            p for f, p in fut_ports.items() if f.result() is not None
        )

    servers: list[dict[str, Any]] = []
    if ollama_info["online"]:
        servers.append({"name": "Ollama", "models": ollama_info["models"], "url": ol_base})
    if lmstudio_info["online"]:
        servers.append({"name": "LM Studio", "models": lmstudio_info["models"], "url": lm_base})
    for p in discovered_ports:
        if (p == 11434 and ollama_info["online"]) or (p == 1234 and lmstudio_info["online"]):
            continue
        srv_name = "llama-server (:8080)" if p == 8080 else f"Local :{p}"
        servers.append({"name": srv_name, "models": [], "url": f"http://localhost:{p}/v1"})

    return {
        "ollama": ollama_info,
        "lmstudio": lmstudio_info,
        "discovered_ports": discovered_ports,
        "all_local_online": bool(ollama_info["online"] or lmstudio_info["online"] or discovered_ports),
        "servers": servers,
    }
