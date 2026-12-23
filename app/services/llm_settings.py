"""大模型运行时配置：优先读取 data/llm_settings.json，否则回退到 .env。"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import settings

_FILENAME = "llm_settings.json"
_lock = threading.RLock()
_cached: "LLMConfig | None" = None
_source = "env"


class ConfigError(ValueError):
    """配置值不合法。"""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float
    max_tokens: int
    timeout: float
    max_retries: int


def _file() -> Path:
    return settings.DATA_DIR / _FILENAME


def _env_config() -> LLMConfig:
    return LLMConfig(
        base_url=(settings.LLM_BASE_URL or "").strip().rstrip("/"),
        api_key=(settings.LLM_API_KEY or "").strip(),
        model=(settings.LLM_MODEL or "").strip(),
        temperature=float(settings.LLM_TEMPERATURE),
        max_tokens=int(settings.LLM_MAX_TOKENS),
        timeout=float(settings.LLM_TIMEOUT),
        max_retries=int(settings.LLM_MAX_RETRIES),
    )


def normalize_base_url(value: str) -> str:
    url = str(value or "").strip().rstrip("/")
    if not url:
        raise ConfigError("请填写服务地址")
    if not url.startswith(("http://", "https://")):
        raise ConfigError("服务地址必须以 http:// 或 https:// 开头")
    return url


def _coerce(values: dict) -> LLMConfig:
    base_url = normalize_base_url(values.get("base_url", ""))
    model = str(values.get("model", "")).strip()
    if not model:
        raise ConfigError("请填写模型名称")

    try:
        temperature = float(values.get("temperature", 0.3))
        max_tokens = int(values.get("max_tokens", 1024))
        timeout = float(values.get("timeout", 60))
        max_retries = int(values.get("max_retries", 2))
    except (TypeError, ValueError) as e:
        raise ConfigError(f"数值配置不合法：{e}") from e

    if not 0 <= temperature <= 2:
        raise ConfigError("temperature 需要在 0 到 2 之间")
    if not 1 <= max_tokens <= 32768:
        raise ConfigError("max_tokens 需要在 1 到 32768 之间")
    if not 1 <= timeout <= 600:
        raise ConfigError("timeout 需要在 1 到 600 秒之间")
    if not 0 <= max_retries <= 10:
        raise ConfigError("max_retries 需要在 0 到 10 之间")

    return LLMConfig(
        base_url=base_url,
        api_key=str(values.get("api_key", "") or "").strip(),
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
    )


def _read_file() -> LLMConfig | None:
    path = _file()
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigError("配置文件内容不是对象")
        values = asdict(_env_config())
        for key in values:
            # 文件里显式写的空字符串也要保留，例如清空 API Key
            if key in raw and raw[key] is not None:
                values[key] = raw[key]
        return _coerce(values)
    except Exception as e:
        print(f"[warn] 读取 {path.name} 失败，回退到 .env：{e}")
        return None


def load() -> LLMConfig:
    global _cached, _source
    with _lock:
        if _cached is None:
            file_config = _read_file()
            if file_config is not None:
                _cached, _source = file_config, "file"
            else:
                _cached, _source = _env_config(), "env"
        return _cached


def apply(config: LLMConfig | None = None) -> LLMConfig:
    """把运行时配置写回 settings，调用方无需关心配置来源。"""
    global _cached
    with _lock:
        cfg = config or load()
        settings.LLM_BASE_URL = cfg.base_url
        settings.LLM_API_KEY = cfg.api_key
        settings.LLM_MODEL = cfg.model
        settings.LLM_TEMPERATURE = cfg.temperature
        settings.LLM_MAX_TOKENS = cfg.max_tokens
        settings.LLM_TIMEOUT = cfg.timeout
        settings.LLM_MAX_RETRIES = cfg.max_retries
        _cached = cfg
        return cfg


def _write(config: LLMConfig) -> None:
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def save(values: dict) -> LLMConfig:
    """保存配置。api_key 为 None 表示沿用原值，空字符串表示清空。"""
    global _source
    with _lock:
        current = load()
        merged = asdict(current)
        for key in ("base_url", "model", "temperature", "max_tokens", "timeout", "max_retries"):
            if values.get(key) is not None:
                merged[key] = values[key]
        if values.get("api_key") is not None:
            merged["api_key"] = values["api_key"]

        config = _coerce(merged)
        _write(config)
        _cached, _source = config, "file"
        return apply(config)


def draft(**overrides) -> LLMConfig:
    """用当前配置 + 临时覆盖值构造一份配置，供测试连接 / 拉模型使用。"""
    values = asdict(load())
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
    return _coerce(values)


def preview_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:3]}…{key[-4:]}"


def describe() -> dict:
    cfg = load()
    return {
        "base_url": cfg.base_url,
        "model": cfg.model,
        "api_key_set": bool(cfg.api_key),
        "api_key_preview": preview_key(cfg.api_key),
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "timeout": cfg.timeout,
        "max_retries": cfg.max_retries,
        "configured": bool(cfg.base_url and cfg.model),
        "source": _source,
    }


def reset() -> LLMConfig:
    """删除页面保存的配置，回到 .env。"""
    global _cached, _source
    with _lock:
        try:
            _file().unlink()
        except FileNotFoundError:
            pass
        _cached = None
        _source = "env"
        return apply(_env_config())
