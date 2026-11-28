"""Settings for AI Desk, read once from the environment and config/models.toml.

A profile maps each role (fast, main, reasoning, judge, embed, image, and the optional safety model) to a route: the provider
that serves it and the model name that provider knows. One repo runs several ways:
  kodekey    the always-on AI Engineering box (KodeKey chat, local Ollama embeddings)
  gpu-local  GPU box sessions (open models through Ollama, KodeKey judge)
  gpu-mixed  GPU box sessions: Qwen3 answers locally; guard, rewrites and judge on KodeKey
  k8s-llmd   phase 9: answers from vLLM behind llm-d on k3s (the fine-tuned Qwen3-1.7B), rest as gpu-mixed
  cpu-local  the local code path on CPU with a tiny model
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
ROLES = ("fast", "main", "reasoning", "judge", "embed", "image", "safety")
BASE_URL_ENV = {"kodekey": "OPENAI_BASE_URL", "ollama": "OLLAMA_BASE_URL", "guard": "AIDESK_GUARD_BASE_URL",
                "llmd": "AIDESK_LLMD_BASE_URL"}


def _load_env_files() -> None:
    # The KodeBox image keeps the KodeKey settings in ~/.env. A repo-level .env may add to it.
    # Values already exported in the shell always win.
    for path in (Path.home() / ".env", REPO_ROOT / ".env"):
        if path.is_file():
            load_dotenv(path, override=False)


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str = field(repr=False)
    needs_key: bool
    metered: bool
    json_schema: bool
    embed_dimensions_param: bool
    reasoning_effort_none: bool
    chat_template_no_think: bool = False


@dataclass(frozen=True)
class Route:
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class Settings:
    provider: str  # "fake", or the active profile's default provider
    profile: str
    providers: dict[str, ProviderConfig]
    routes: dict[str, Route]
    default_provider: str
    no_think: frozenset[str]
    embed_dimensions: int
    embed_mode: str
    embed_query_instruction: str
    embed_query_format: str
    query_expansion: str
    playground_models: list[str]
    probe_models: list[str]
    data_dir: Path
    cache_enabled: bool
    run_token_cap: int
    daily_token_cap: int
    search_backend: str
    searxng_url: str
    kb_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "aidesk.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def models(self) -> dict[str, str]:
        """Role -> model name (without the provider), for display and the probe."""
        return {role: route.model for role, route in self.routes.items()}

    @property
    def base_url(self) -> str:
        return self.providers["kodekey"].base_url

    @property
    def api_key(self) -> str:
        return self.providers["kodekey"].api_key

    def model_for(self, role: str) -> str:
        return self.route_for(role).model

    def route_for(self, role: str) -> Route:
        if role not in self.routes:
            raise KeyError(f"unknown model role {role!r}; known roles: {sorted(self.routes)}")
        return self.routes[role]

    def parse_model(self, spec: str, default_provider: str | None = None) -> Route:
        return parse_route(spec, self.providers, default_provider or self.default_provider)

    def is_metered(self, provider: str) -> bool:
        cfg = self.providers.get(provider)
        return bool(cfg and cfg.metered) and self.provider != "fake"


def parse_route(spec: str, providers: dict, default_provider: str) -> Route:
    """'ollama:qwen3:8b' -> (ollama, qwen3:8b). 'claude-haiku-5-5' -> (default provider, name)."""
    spec = spec.strip()
    head, sep, rest = spec.partition(":")
    if sep and head in providers and rest:
        return Route(head, rest)
    return Route(default_provider, spec)


def _read_models_toml() -> dict:
    path = Path(os.environ.get("AIDESK_MODELS_FILE", REPO_ROOT / "config" / "models.toml"))
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _providers(raw: dict) -> dict[str, ProviderConfig]:
    out = {}
    for name, cfg in raw.get("providers", {}).items():
        key_env = str(cfg.get("api_key_env", "")).strip()
        base_url = os.environ.get(BASE_URL_ENV.get(name, f"AIDESK_{name.upper()}_BASE_URL"), "").strip()
        out[name] = ProviderConfig(
            name=name,
            base_url=base_url or str(cfg["base_url"]),
            api_key=os.environ.get(key_env, "").strip() if key_env else "unused",
            needs_key=bool(key_env),
            metered=bool(cfg.get("metered", False)),
            json_schema=bool(cfg.get("json_schema", False)),
            embed_dimensions_param=bool(cfg.get("embed_dimensions_param", True)),
            reasoning_effort_none=bool(cfg.get("reasoning_effort_none", False)),
            chat_template_no_think=bool(cfg.get("chat_template_no_think", False)),
        )
    return out


def _legacy_profile(raw: dict) -> dict:
    """Older models.toml files had a single [roles] table served by KodeKey."""
    return {"default_provider": "kodekey", "no_think": [], "roles": dict(raw.get("roles", {}))}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_env_files()
    raw = _read_models_toml()
    providers = _providers(raw) or _providers(
        {"providers": {"kodekey": {"base_url": "https://api.ai.kodekloud.com/v1", "api_key_env": "OPENAI_API_KEY",
                                   "metered": True}}}
    )

    profiles = raw.get("profiles") or {"kodekey": _legacy_profile(raw)}
    profile_name = (os.environ.get("AIDESK_PROFILE", "").strip()
                    or raw.get("profile", {}).get("active", "") or next(iter(profiles)))
    if profile_name not in profiles:
        raise ValueError(f"AIDESK_PROFILE {profile_name!r} is not defined; known profiles: {sorted(profiles)}")
    prof = profiles[profile_name]
    default_provider = prof.get("default_provider", "kodekey")
    if default_provider not in providers:
        raise ValueError(f"profile {profile_name!r} uses unknown provider {default_provider!r}")

    routes: dict[str, Route] = {}
    for role in ROLES:
        spec = os.environ.get(f"AIDESK_MODEL_{role.upper()}", "").strip() or prof.get("roles", {}).get(role, "")
        if spec:
            routes[role] = parse_route(spec, providers, default_provider)

    mode = os.environ.get("AIDESK_PROVIDER", "").strip().lower()
    if mode in {"", "auto"}:
        default_cfg = providers[default_provider]
        mode = "fake" if default_cfg.needs_key and not default_cfg.api_key else "live"
    if mode in {"kodekey", "live", "ollama"}:
        mode = default_provider
    elif mode != "fake":
        raise ValueError(f"AIDESK_PROVIDER must be live, kodekey or fake, not {mode!r}")

    playground = [str(parse_route(m, providers, "kodekey")) for m in raw.get("playground", {}).get("models", [])]
    playground += [str(parse_route(m, providers, default_provider)) for m in prof.get("playground_extra", [])]

    data_dir = Path(os.environ.get("AIDESK_DATA_DIR", REPO_ROOT / "var")).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    emb = raw.get("embeddings", {})

    return Settings(
        provider=mode,
        profile=profile_name,
        providers=providers,
        routes=routes,
        default_provider=default_provider,
        no_think=frozenset(prof.get("no_think", [])),
        embed_dimensions=int(emb.get("dimensions", 512)),
        embed_mode=os.environ.get("AIDESK_EMBEDDINGS", emb.get("mode", "auto")).strip().lower(),
        embed_query_instruction=str(emb.get("query_instruction", "")).strip(),
        embed_query_format=str(emb.get("query_format", "Instruct: {instruction}\nQuery: {text}")),
        query_expansion=os.environ.get("AIDESK_QUERY_EXPANSION",
                                       raw.get("retrieval", {}).get("query_expansion", "auto")).strip().lower(),
        playground_models=playground,
        probe_models=list(raw.get("probe", {}).get("chat", [])),
        data_dir=data_dir,
        cache_enabled=os.environ.get("AIDESK_CACHE", "1").strip() != "0",
        run_token_cap=_int_env("AIDESK_RUN_TOKEN_CAP", 40_000),
        daily_token_cap=_int_env("AIDESK_DAILY_TOKEN_CAP", 150_000),
        search_backend=os.environ.get("AIDESK_SEARCH", "ddgs").strip().lower(),
        searxng_url=os.environ.get("AIDESK_SEARXNG_URL", "http://127.0.0.1:8090").strip().rstrip("/"),
        kb_dir=Path(os.environ.get("AIDESK_KB_DIR", REPO_ROOT / "data" / "kb")),
    )


def reset_settings() -> None:
    """Forget cached settings (tests change the environment between cases)."""
    get_settings.cache_clear()
