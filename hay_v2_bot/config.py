"""
Конфигурация VPg07 hay_v2_bot.

Загружает переменные окружения из .env файла и предоставляет
безопасный доступ к конфигурации через lazy-loading pattern.

НЕ выводит значения секретных переменных (ключи, токены, URL).
Импорт config.py НЕ вызывает ValueError.
Валидация происходит только при вызове get_settings().
"""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Загрузка переменных окружения
# ---------------------------------------------------------------------------

_project_root = Path(__file__).resolve().parent.parent
_dotenv_path = _project_root / ".env"
load_dotenv(dotenv_path=_dotenv_path)


# ---------------------------------------------------------------------------
# Константы (не требуют переменных окружения)
# ---------------------------------------------------------------------------

DOCUMENTS_TOP_K: int = 5
MAX_FILE_SIZE_MB: int = 20
MAX_DOCUMENT_CHARS: int = 150_000
SUMMARY_MAX_INPUT_CHARS: int = 12_000


# ---------------------------------------------------------------------------
# Settings dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    """Неизменяемая конфигурация VPg07.

    Поля:
        PROXYAPI_KEY: Ключ API ProxyAPI.
        LLM_BASE_URL: Base URL ProxyAPI (OpenAI-compatible).
        EMBEDDING_MODEL: Модель embedding через ProxyAPI.
        CHAT_MODEL: Модель chat через ProxyAPI.
        PINECONE_API_KEY: Ключ API Pinecone.
        PINECONE_INDEX_NAME: Имя индекса Pinecone.
        PINECONE_MEMORY_NAMESPACE: Namespace для персональной памяти.
        PINECONE_DOCUMENTS_NAMESPACE: Namespace для загруженных документов.
        TELEGRAM_BOT_TOKEN: Токен Telegram-бота (может быть None).
    """

    PROXYAPI_KEY: str
    LLM_BASE_URL: str
    EMBEDDING_MODEL: str
    CHAT_MODEL: str
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str
    PINECONE_MEMORY_NAMESPACE: str
    PINECONE_DOCUMENTS_NAMESPACE: str
    TELEGRAM_BOT_TOKEN: str | None = None

    @property
    def documents_namespace(self) -> str:
        """Alias для PINECONE_DOCUMENTS_NAMESPACE."""
        return self.PINECONE_DOCUMENTS_NAMESPACE

    @property
    def memory_namespace(self) -> str:
        """Alias для PINECONE_MEMORY_NAMESPACE."""
        return self.PINECONE_MEMORY_NAMESPACE


# ---------------------------------------------------------------------------
# Lazy-loading settings
# ---------------------------------------------------------------------------

_REQUIRED_VARS = [
    "PROXYAPI_KEY",
    "LLM_BASE_URL",
    "EMBEDDING_MODEL",
    "CHAT_MODEL",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "PINECONE_MEMORY_NAMESPACE",
    "PINECONE_DOCUMENTS_NAMESPACE",
]


def get_settings(require_telegram: bool = False) -> Settings:
    """Загружает и валидирует конфигурацию.

    НЕ вызывает ошибки при импорте.
    Валидация происходит только при явном вызове этой функции.

    Args:
        require_telegram: Если True, проверяет наличие TELEGRAM_BOT_TOKEN.
            По умолчанию False — токен не обязателен для работы
            components и pipelines.

    Returns:
        Settings — неизменяемый объект с конфигурацией.

    Raises:
        ValueError: Если отсутствует обязательная переменная окружения.
            Сообщение содержит только имя переменной, без её значения.

    Пример:
        >>> settings = get_settings()
        >>> settings.PROXYAPI_KEY
        'sk-...'  # (реальное значение не выводится)

        >>> settings = get_settings(require_telegram=True)
        # Проверит также TELEGRAM_BOT_TOKEN
    """
    missing = [name for name in _REQUIRED_VARS if not os.environ.get(name)]
    if missing:
        raise ValueError(
            f"Не задана обязательная переменная окружения: {missing[0]}"
        )

    if require_telegram:
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        if not token:
            raise ValueError(
                "Не задана обязательная переменная окружения: TELEGRAM_BOT_TOKEN"
            )
        return Settings(
            PROXYAPI_KEY=os.environ["PROXYAPI_KEY"],
            LLM_BASE_URL=os.environ["LLM_BASE_URL"],
            EMBEDDING_MODEL=os.environ["EMBEDDING_MODEL"],
            CHAT_MODEL=os.environ["CHAT_MODEL"],
            PINECONE_API_KEY=os.environ["PINECONE_API_KEY"],
            PINECONE_INDEX_NAME=os.environ["PINECONE_INDEX_NAME"],
            PINECONE_MEMORY_NAMESPACE=os.environ["PINECONE_MEMORY_NAMESPACE"],
            PINECONE_DOCUMENTS_NAMESPACE=os.environ["PINECONE_DOCUMENTS_NAMESPACE"],
            TELEGRAM_BOT_TOKEN=token,
        )

    return Settings(
        PROXYAPI_KEY=os.environ["PROXYAPI_KEY"],
        LLM_BASE_URL=os.environ["LLM_BASE_URL"],
        EMBEDDING_MODEL=os.environ["EMBEDDING_MODEL"],
        CHAT_MODEL=os.environ["CHAT_MODEL"],
        PINECONE_API_KEY=os.environ["PINECONE_API_KEY"],
        PINECONE_INDEX_NAME=os.environ["PINECONE_INDEX_NAME"],
        PINECONE_MEMORY_NAMESPACE=os.environ["PINECONE_MEMORY_NAMESPACE"],
        PINECONE_DOCUMENTS_NAMESPACE=os.environ["PINECONE_DOCUMENTS_NAMESPACE"],
        TELEGRAM_BOT_TOKEN=None,
    )
