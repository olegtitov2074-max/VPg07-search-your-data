"""
main.py — точка входа для VPg07 hay_v2_bot.

Запускает Telegram-бота с RAG-функциональностью.

Создаёт:
1. IngestionPipeline — для загрузки документов в Pinecone
2. DocumentsRAGPipeline — для RAG-ответов
3. VPg07TelegramBot — Telegram-бот

Не выводит API-ключи, токены или реальные URL.

Usage:
    python -m hay_v2_bot
    или
    python hay_v2_bot/main.py
"""

from __future__ import annotations

import logging
from pathlib import Path

from dotenv import load_dotenv

from hay_v2_bot.config import get_settings
from hay_v2_bot.bot.telegram_bot import VPg07TelegramBot
from hay_v2_bot.pipelines.generation_pipeline import DocumentsRAGPipeline
from hay_v2_bot.pipelines.ingestion_pipeline import IngestionPipeline

# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Точка входа для VPg07 hay_v2_bot.

    1. Загружает .env
    2. Валидирует конфигурацию через get_settings(require_telegram=True)
    3. Создаёт IngestionPipeline, DocumentsRAGPipeline и VPg07TelegramBot
    4. Запускает polling
    """
    # Загрузка .env (дублирует load_dotenv из config.py, безопасно)
    _project_root = Path(__file__).resolve().parent
    _dotenv_path = _project_root / ".env"
    load_dotenv(dotenv_path=_dotenv_path)

    # Валидация конфигурации + проверка TELEGRAM_BOT_TOKEN
    try:
        settings = get_settings(require_telegram=True)
        logger.info("Конфигурация валидна")
    except ValueError as e:
        logger.error("Ошибка конфигурации: %s", e)
        raise

    # Создание компонентов
    # Ingestion pipeline (ProxyAPI key для embedding/chat,
    # Pinecone key для document store)
    ingestion_pipeline = IngestionPipeline(
        api_key=settings.PROXYAPI_KEY,
        pinecone_api_key=settings.PINECONE_API_KEY,
        index_name=settings.PINECONE_INDEX_NAME,
        namespace=settings.documents_namespace,
        embedding_model=settings.EMBEDDING_MODEL,
        chat_model=settings.CHAT_MODEL,
        api_base_url=settings.LLM_BASE_URL,
    )

    # RAG generation pipeline
    generation_pipeline = DocumentsRAGPipeline(
        api_key=settings.PROXYAPI_KEY,
        pinecone_api_key=settings.PINECONE_API_KEY,
        index_name=settings.PINECONE_INDEX_NAME,
        namespace=settings.documents_namespace,
        embedding_model=settings.EMBEDDING_MODEL,
        chat_model=settings.CHAT_MODEL,
        api_base_url=settings.LLM_BASE_URL,
    )

    # Создание и запуск бота
    try:
        bot = VPg07TelegramBot(
            bot_token=settings.TELEGRAM_BOT_TOKEN,  # type: ignore[arg-type]
            ingestion_pipeline=ingestion_pipeline,
            generation_pipeline=generation_pipeline,
        )
        bot.run()
    except KeyboardInterrupt:
        logger.info("Telegram бот остановлен пользователем")
    except Exception as e:
        logger.error("Неожиданная ошибка: %s", e, exc_info=True)
        raise


if __name__ == "__main__":
    main()
