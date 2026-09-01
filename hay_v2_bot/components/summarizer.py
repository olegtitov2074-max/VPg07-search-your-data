"""
DocumentSummarizer — генерация one-sentence summary.

Создаёт краткое однопредложное резюме загруженных документов
через LLM (ProxyAPI) без использования локальных моделей,
transformers, torch или sentence_transformers.

Не создаёт embeddings и не обращается к Pinecone.
Работает только с итоговым текстом chunk'ов.
"""

from __future__ import annotations

import logging

from haystack import Document
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from hay_v2_bot.config import SUMMARY_MAX_INPUT_CHARS

logger = logging.getLogger(__name__)


class DocumentSummarizer:
    """Генерирует однопредложное резюме списка Document'ов через LLM.

    Использует OpenAIChatGenerator через ProxyAPI для создания
    краткого описания содержания загруженных документов.

    Не использует локальные модели, embeddings или векторные хранилища.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        api_base_url: str,
    ) -> None:
        """Инициализирует суммаризатор.

        Args:
            api_key: Ключ API ProxyAPI.
            model: Модель LLM для генерации summary.
            api_base_url: Base URL ProxyAPI.

        Raises:
            ValueError: Если api_key, model или api_base_url пусты.
        """
        # Валидация входных параметров
        for name, value in (
            ("api_key", api_key),
            ("model", model),
            ("api_base_url", api_base_url),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Не задан обязательный параметр: {name}")

        self._model: str = model.strip()
        self._api_base_url: str = api_base_url.strip()

        # Создаём один экземпляр генератора
        self._generator = OpenAIChatGenerator(
            api_key=Secret.from_token(api_key),
            model=model,
            api_base_url=api_base_url,
        )

    def summarize(self, documents: list[Document]) -> str:
        """Генерирует однопредложное резюме Document'ов.

        Алгоритм:
        1. Собирает непустой content из всех документов.
        2. Ограничивает суммарный текст константой SUMMARY_MAX_INPUT_CHARS.
        3. Формирует system + user prompt.
        4. Вызывает LLM через ProxyAPI.
        5. Возвращает одно предложение или fallback-строку.

        Args:
            documents: Список Document'ов для суммаризации.
                Берётся content из каждого Document.
                Documents с пустым content игнорируются.

        Returns:
            Одно предложение — краткое содержание документов.
            Или точная fallback-строка при ошибке / пустом тексте.

        Raises:
            Exception: Ошибка генератора LLM (пробрасывается после логирования).
        """
        # ------------------------------------------------------------------
        # 1. Сбор текста из документов
        # ------------------------------------------------------------------
        text_parts: list[str] = []

        for doc in documents:
            content = doc.content
            if content and isinstance(content, str) and content.strip():
                text_parts.append(content.strip())

        if not text_parts:
            return "Документ не содержит извлечённого текста."

        # ------------------------------------------------------------------
        # 2. Ограничение размера текста
        # ------------------------------------------------------------------
        document_text = "\n".join(text_parts)

        if len(document_text) > SUMMARY_MAX_INPUT_CHARS:
            document_text = document_text[:SUMMARY_MAX_INPUT_CHARS]

        # ------------------------------------------------------------------
        # 3. Формирование prompt
        # ------------------------------------------------------------------
        messages: list[ChatMessage] = [
            ChatMessage.from_system(
                "Ты создаёшь краткое описание загруженного пользователем "
                "документа для Telegram-бота."
            ),
            ChatMessage.from_user(
                "Сформулируй на русском языке одно информативное предложение "
                "длиной не более 35 слов. Не добавляй приветствие, markdown, "
                "списки, заголовок, кавычки или пояснения. Опиши только тему "
                "и ключевое содержание документа.\n\n"
                f"Текст документа:\n{document_text}"
            ),
        ]

        # ------------------------------------------------------------------
        # 4. Вызов LLM
        # ------------------------------------------------------------------
        try:
            result = self._generator.run(messages=messages)
        except Exception as exc:
            logger.error(
                "Summarizer generation failed | error_type=%s",
                type(exc).__name__,
            )
            raise

        # ------------------------------------------------------------------
        # 5. Обработка ответа
        # ------------------------------------------------------------------
        replies = result.get("replies")
        if not replies:
            return "Не удалось сформировать краткое описание документа."

        first_reply = replies[0]
        answer_text = ""
        if isinstance(first_reply, ChatMessage):
            answer_text = first_reply.text or ""
        elif isinstance(first_reply, str):
            answer_text = first_reply

        answer_text = answer_text.strip()

        if not answer_text:
            return "Не удалось сформировать краткое описание документа."

        return answer_text
