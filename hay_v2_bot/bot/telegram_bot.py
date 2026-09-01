"""
VPg07TelegramBot — Telegram бот для VPg07 hay_v2_bot.

Обрабатывает команды (/start, /help),
текстовые сообщения и файлы пользователей.

NOTES:
- Использует pyTelegramBotAPI (telebot).
- НЕ вызывает реальные API во время импорта.
- Интегрируется с IngestionPipeline и DocumentsRAGPipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import telebot
from telebot import types

from hay_v2_bot.components.file_handler import (
    SUPPORTED_EXTENSIONS,
    TelegramFileHandler,
)
from hay_v2_bot.pipelines.ingestion_pipeline import IngestionPipeline
from hay_v2_bot.pipelines.generation_pipeline import DocumentsRAGPipeline

logger = logging.getLogger(__name__)

# Максимальная длина сообщения Telegram
_MAX_TELEGRAM_TEXT = 4096


class VPg07TelegramBot:
    """Telegram бот с поддержкой RAG и загрузки документов.

    Команды:
    - /start: приветствие и описание возможностей
    - /help: примеры запросов

    Обработчики:
    - Текстовые сообщения: RAG-ответ по загруженным документам
    - Файлы: ingestion в Pinecone + summary
    """

    def __init__(
        self,
        bot_token: str,
        ingestion_pipeline: IngestionPipeline,
        generation_pipeline: DocumentsRAGPipeline,
    ) -> None:
        """Инициализирует Telegram бота.

        Args:
            bot_token: Токен Telegram-бота.
            ingestion_pipeline: Pipeline для загрузки документов.
            generation_pipeline: Pipeline для RAG-ответов.

        Raises:
            ValueError: Если параметры некорректны.
        """
        # Валидация входных параметров
        if not isinstance(bot_token, str) or not bot_token.strip():
            raise ValueError("Не задан обязательный параметр: bot_token")

        if not isinstance(ingestion_pipeline, IngestionPipeline):
            raise ValueError(
                "ingestion_pipeline должен быть экземпляром IngestionPipeline"
            )

        if not isinstance(generation_pipeline, DocumentsRAGPipeline):
            raise ValueError(
                "generation_pipeline должен быть экземпляром DocumentsRAGPipeline"
            )

        self._bot_token: str = bot_token.strip()
        self._ingestion_pipeline = ingestion_pipeline
        self._generation_pipeline = generation_pipeline
        self._file_handler = TelegramFileHandler()

        # Создаём бота
        self._bot = telebot.TeleBot(self._bot_token)

        # ------------------------------------------------------------------
        # Регистрация handlers
        # ------------------------------------------------------------------
        self._bot.register_message_handler(
            self._handle_start,
            commands=["start"],
        )
        self._bot.register_message_handler(
            self._handle_help,
            commands=["help"],
        )
        self._bot.register_message_handler(
            self._handle_clear,
            commands=["clear"],
        )
        self._bot.register_message_handler(
            self._handle_document,
            content_types=["document"],
        )
        self._bot.register_message_handler(
            self._handle_text,
            content_types=["text"],
            func=lambda message: bool(
                message.text and not message.text.startswith("/")
            ),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _send_message(self, chat_id: int, text: str) -> None:
        """Отправляет сообщение в чат.

        Args:
            chat_id: ID чата Telegram.
            text: Текст сообщения.
        """
        self._bot.send_message(chat_id, text)

    def _send_or_split(self, chat_id: int, text: str) -> None:
        """Отправляет текст, разбивая на части если нужно.

        Args:
            chat_id: ID чата Telegram.
            text: Текст сообщения.
        """
        if len(text) <= _MAX_TELEGRAM_TEXT:
            self._send_message(chat_id, text)
            return

        paragraphs = text.split("\n\n")
        current_chunk = ""

        for para in paragraphs:
            test = (
                current_chunk + "\n\n" + para
                if current_chunk
                else para
            )
            if len(test) > _MAX_TELEGRAM_TEXT:
                if current_chunk:
                    self._send_message(chat_id, current_chunk)
                current_chunk = para
            else:
                current_chunk = test

        if current_chunk:
            self._send_message(chat_id, current_chunk)

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def _handle_start(self, message: types.Message) -> None:
        """Обработчик команды /start."""
        text = (
            "Привет! Я помогу искать информацию в ваших документах. "
            "Отправьте PDF, DOCX, PPTX, XLSX, HTML, Markdown или TXT-файл, "
            "а затем задайте вопрос по его содержимому."
        )
        self._send_message(message.chat.id, text)

    def _handle_help(self, message: types.Message) -> None:
        """Обработчик команды /help."""
        exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        text = (
            f"Поддерживаемые форматы: {exts}.\n\n"
            "После загрузки бот создаёт краткое резюме файла. "
            "Вопросы по документам задавайте обычным текстом.\n\n"
            "/clear — очистка диалогового контекста доступна в версии "
            "VPg06. Загруженные документы в этой версии (VPg07) не "
            "удаляются автоматически."
        )
        self._send_or_split(message.chat.id, text)

    # ------------------------------------------------------------------
    # Clear handler
    # ------------------------------------------------------------------

    def _handle_clear(self, message: types.Message) -> None:
        """Обработчик команды /clear.

        Очистка диалогового контекста доступна в VPg06.
        Загруженные документы в VPg07 не удаляются.
        """
        self._send_message(
            message.chat.id,
            "Очистка диалогового контекста доступна в предыдущей версии "
            "бота. Загруженные документы в этой версии не удаляются "
            "автоматически.",
        )

    # ------------------------------------------------------------------
    # Document handler
    # ------------------------------------------------------------------

    def _handle_document(self, message: types.Message) -> None:
        """Обработчик загруженных документов."""
        chat_id = message.chat.id
        user_id = str(message.from_user.id)
        temp_path: str = ""

        try:
            document = message.document
            filename = document.file_name or "unknown_file"

            # Валидация имени файла
            if not self._file_handler.validate_filename(filename):
                exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                self._send_message(
                    chat_id,
                    f"Файл с расширением .{Path(filename).suffix} не "
                    f"поддерживается. Поддерживаемые форматы: {exts}.",
                )
                return

            # Уведомление пользователю
            self._send_message(
                chat_id,
                "Файл получен. Запускаю анализ и сохранение. "
                "Это может занять немного времени…",
            )

            # Скачивание файла
            file_info = self._bot.get_file(document.file_id)
            file_bytes = self._bot.download_file(file_info.file_path)

            # Безопасный temp path
            temp_path = self._file_handler.create_temp_path(filename)

            # Запись bytes в temp file
            with open(temp_path, "wb") as f:
                f.write(file_bytes)

            # Ingestion
            result = self._ingestion_pipeline.ingest_file(
                file_path=temp_path,
                user_id=user_id,
                telegram_file_id=document.file_id,
                filename=filename,
            )

            # Ответ пользователю
            if result["status"] == "success":
                self._send_message(
                    chat_id,
                    "Готово. Я изучил этот файл, теперь можем его обсудить.",
                )
                self._send_message(chat_id, result["summary"])
            elif result["status"] == "empty":
                self._send_message(chat_id, result["summary"])

        except ValueError as exc:
            logger.error(
                "Document handler validation error | user_id=%s | error=%s",
                user_id,
                str(exc),
            )
            self._send_message(
                chat_id,
                "Не удалось обработать файл. Проверьте формат и "
                "попробуйте ещё раз.",
            )
        except Exception as exc:
            logger.error(
                "Document handler failed | user_id=%s | error_type=%s",
                user_id,
                type(exc).__name__,
            )
            self._send_message(
                chat_id,
                "Не удалось обработать файл. Проверьте формат и "
                "попробуйте ещё раз.",
            )
        finally:
            # Очистка temp file
            try:
                if temp_path:
                    path = Path(temp_path)
                    if path.exists():
                        path.unlink()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Text handler
    # ------------------------------------------------------------------

    def _handle_text(self, message: types.Message) -> None:
        """Обработчик текстовых сообщений."""
        chat_id = message.chat.id
        user_id = str(message.from_user.id)
        question = message.text.strip()

        if not question:
            return

        try:
            result = self._generation_pipeline.answer(
                user_id=user_id,
                question=question,
            )

            if result["status"] in ("success", "no_documents"):
                self._send_or_split(chat_id, result["answer"])
            else:
                self._send_message(
                    chat_id,
                    "Не удалось обработать вопрос. Попробуйте ещё раз "
                    "немного позже.",
                )

        except Exception as exc:
            logger.error(
                "Text handler failed | user_id=%s | error_type=%s",
                user_id,
                type(exc).__name__,
            )
            self._send_message(
                chat_id,
                "Не удалось обработать вопрос. Попробуйте ещё раз "
                "немного позже.",
            )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Запускает Telegram бота."""
        logger.info("VPg07TelegramBot starting polling…")
        self._bot.infinity_polling(skip_pending=True)
