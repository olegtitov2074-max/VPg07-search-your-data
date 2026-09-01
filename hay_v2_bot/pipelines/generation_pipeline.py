"""
DocumentsRAGPipeline — RAG-ответы по загруженным документам.

Создаёт query embedding через ProxyAPI, ищет релевантные chunks
в documents namespace с user_id filter, формирует answer через
OpenAIChatGenerator.

Не использует локальные embeddings, не обращается к memory namespace VPg06.
"""

from __future__ import annotations

import logging
from typing import Any

from haystack import Document
from haystack.components.embedders import OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from hay_v2_bot.components.document_store import UserDocumentsStore
from hay_v2_bot.config import MAX_DOCUMENT_CHARS

logger = logging.getLogger(__name__)


class DocumentsRAGPipeline:
    """RAG-конвейер для ответов по загруженным документам.

    Использует ProxyAPI для query embedding и chat generation.
    Не создаёт embeddings через локальные модели.
    Не обращается к memory namespace VPg06.
    """

    def __init__(
        self,
        api_key: str,
        pinecone_api_key: str,
        index_name: str,
        namespace: str,
        embedding_model: str,
        chat_model: str,
        api_base_url: str,
        top_k: int = 5,
    ) -> None:
        """Инициализирует RAG-конвейер.

        Args:
            api_key: Ключ API ProxyAPI (для embedding и chat).
            pinecone_api_key: Ключ API Pinecone (для UserDocumentsStore).
            index_name: Имя индекса Pinecone.
            namespace: Namespace для документов пользователей.
            embedding_model: Модель embedding через ProxyAPI.
            chat_model: Модель chat для OpenAIChatGenerator.
            api_base_url: Base URL ProxyAPI.
            top_k: Количество возвращаемых документов.

        Raises:
            ValueError: Если параметры некорректны.
        """
        # Валидация параметров
        for name, value in (
            ("api_key", api_key),
            ("pinecone_api_key", pinecone_api_key),
            ("index_name", index_name),
            ("namespace", namespace),
            ("embedding_model", embedding_model),
            ("chat_model", chat_model),
            ("api_base_url", api_base_url),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Не задан обязательный параметр: {name}")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k должен быть положительным целым числом")

        # Сохраняем параметры для ленивого создания
        self._api_key: str = api_key
        self._pinecone_api_key: str = pinecone_api_key
        self._index_name: str = index_name
        self._namespace: str = namespace
        self._embedding_model: str = embedding_model
        self._chat_model: str = chat_model
        self._api_base_url: str = api_base_url
        self._top_k: int = top_k

        # Компоненты создаются лениво
        self._text_embedder: OpenAITextEmbedder | None = None
        self._chat_generator: OpenAIChatGenerator | None = None
        self._documents_store: UserDocumentsStore | None = None

    # ------------------------------------------------------------------
    # Lazy component creation
    # ------------------------------------------------------------------

    def _get_text_embedder(self) -> OpenAITextEmbedder:
        """Лениво создаёт OpenAITextEmbedder.

        Returns:
            Экземпляр OpenAITextEmbedder.
        """
        if self._text_embedder is None:
            self._text_embedder = OpenAITextEmbedder(
                api_key=Secret.from_token(self._api_key),
                model=self._embedding_model,
                api_base_url=self._api_base_url,
            )
        return self._text_embedder

    def _get_chat_generator(self) -> OpenAIChatGenerator:
        """Лениво создаёт OpenAIChatGenerator.

        Returns:
            Экземпляр OpenAIChatGenerator.
        """
        if self._chat_generator is None:
            self._chat_generator = OpenAIChatGenerator(
                api_key=Secret.from_token(self._api_key),
                model=self._chat_model,
                api_base_url=self._api_base_url,
            )
        return self._chat_generator

    def _get_documents_store(self, dimension: int) -> UserDocumentsStore:
        """Лениво создаёт UserDocumentsStore с фактической dimension.

        Args:
            dimension: Размерность embedding.

        Returns:
            Экземпляр UserDocumentsStore.
        """
        if self._documents_store is None:
            self._documents_store = UserDocumentsStore(
                api_key=self._pinecone_api_key,
                index_name=self._index_name,
                namespace=self._namespace,
                dimension=dimension,
            )
        return self._documents_store

    # ------------------------------------------------------------------
    # Main answer method
    # ------------------------------------------------------------------

    def answer(
        self,
        user_id: str,
        question: str,
    ) -> dict:
        """Генерирует ответ на вопрос по загруженным документам.

        Алгоритм:
        1. Создаёт query embedding через ProxyAPI.
        2. Ищет релевантные chunks через Pinecone с user_id filter.
        3. Формирует context из найденных документов.
        4. Генерирует ответ через OpenAIChatGenerator.

        Args:
            user_id: Идентификатор пользователя.
            question: Вопрос пользователя.

        Returns:
            Словарь с результатами:
            {
                "status": "success" | "no_documents",
                "answer": str,
                "documents_count": int,
            }

        Raises:
            ValueError: Если параметры некорректны.
            Exception: Ошибки embedding, retrieval или генерации
                (пробрасываются после логирования).
        """
        # ------------------------------------------------------------------
        # 1. Валидация входных параметров
        # ------------------------------------------------------------------
        user_id_str = str(user_id).strip()
        if not user_id_str:
            raise ValueError("user_id должен быть непустой строкой")

        question_clean = question.strip()
        if not question_clean:
            raise ValueError("question должен быть непустой строкой")

        # ------------------------------------------------------------------
        # 2. Создание query embedding
        # ------------------------------------------------------------------
        text_embedder = self._get_text_embedder()

        try:
            embed_result = text_embedder.run(question_clean)
        except Exception as exc:
            logger.error(
                "RAG embedding failed | user_id=%s | error_type=%s",
                user_id_str,
                type(exc).__name__,
            )
            raise

        query_embedding: list[float] = embed_result.get("embedding", [])

        if not query_embedding:
            raise ValueError("Не удалось получить query embedding")

        # ------------------------------------------------------------------
        # 3. Retrieval через Pinecone
        # ------------------------------------------------------------------
        dimension = len(query_embedding)

        documents_store = self._get_documents_store(dimension=dimension)

        try:
            documents = documents_store.retrieve(
                user_id=user_id_str,
                query_embedding=query_embedding,
                top_k=self._top_k,
            )
        except Exception as exc:
            logger.error(
                "RAG retrieval failed | user_id=%s | error_type=%s",
                user_id_str,
                type(exc).__name__,
            )
            raise

        logger.info(
            "RAG retrieved | user_id=%s | documents_count=%d",
            user_id_str,
            len(documents),
        )

        # ------------------------------------------------------------------
        # 4. Нет документов
        # ------------------------------------------------------------------
        if not documents:
            return {
                "status": "no_documents",
                "answer": (
                    "Я пока не нашёл загруженных документов для ответа "
                    "на этот вопрос. Отправьте PDF, DOCX или другой "
                    "поддерживаемый файл."
                ),
                "documents_count": 0,
            }

        # ------------------------------------------------------------------
        # 5. Сбор context из document.content
        # ------------------------------------------------------------------
        context_parts: list[str] = []
        for i, doc in enumerate(documents, 1):
            content = doc.content or ""
            filename = (doc.meta or {}).get("filename", "unknown")
            chunk_label = f"[chunk_{i}](filename:{filename})"
            context_parts.append(f"{chunk_label} {content}")

        # Ограничиваем общий context
        full_context = "\n\n".join(context_parts)
        if len(full_context) > MAX_DOCUMENT_CHARS:
            full_context = full_context[:MAX_DOCUMENT_CHARS]

        # ------------------------------------------------------------------
        # 6. Формирование prompt
        # ------------------------------------------------------------------
        chat_generator = self._get_chat_generator()

        system_message = ChatMessage.from_system(
            "Ты помощник Telegram-бота для поиска по загруженным "
            "пользователем документам. Отвечай на русском языке. "
            "Используй только предоставленный контекст документов. "
            "Если в контексте нет ответа, честно скажи об этом. "
            "Не выдумывай факты."
        )

        user_prompt = (
            f"Вопрос пользователя:\n{question_clean}\n\n"
            f"Контекст документов:\n{full_context}\n\n"
            "Дай понятный ответ на русском языке на основе "
            "предоставленного контекста документов. "
            "Не используй markdown-таблицы."
        )
        user_message = ChatMessage.from_user(user_prompt)

        messages = [system_message, user_message]

        # ------------------------------------------------------------------
        # 7. Генерация ответа
        # ------------------------------------------------------------------
        try:
            result = chat_generator.run(messages=messages)
        except Exception as exc:
            logger.error(
                "RAG generation failed | user_id=%s | error_type=%s",
                user_id_str,
                type(exc).__name__,
            )
            raise

        # ------------------------------------------------------------------
        # 8. Обработка ответа
        # ------------------------------------------------------------------
        replies = result.get("replies")
        if not replies:
            answer_text = "Не удалось сформировать ответ."
        else:
            first_reply = replies[0]
            if isinstance(first_reply, ChatMessage):
                answer_text = first_reply.text or ""
            elif isinstance(first_reply, str):
                answer_text = first_reply
            else:
                answer_text = "Не удалось сформировать ответ."

        answer_text = answer_text.strip()

        if not answer_text:
            answer_text = "Не удалось сформировать ответ."

        logger.info(
            "RAG completed | user_id=%s | documents_count=%d",
            user_id_str,
            len(documents),
        )

        return {
            "status": "success",
            "answer": answer_text,
            "documents_count": len(documents),
        }
