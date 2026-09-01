"""
UserDocumentsStore — работа с документами пользователей в Pinecone.

Предоставляет интерфейс для сохранения и поиска документов
в отдельном namespace Pinecone (PINECONE_DOCUMENTS_NAMESPACE).

Правила metadata для Document'ов:
    {
        "source_type": "uploaded_document",
        "user_id": str(user_id),
        "file_id": str(telegram_file_id),
        "filename": str(filename),
        "chunk_index": int,
        "page_number": int | None,
        "created_at": ISO-8601 timestamp
    }

Не создаёт embeddings, не обращается к ProxyAPI/OpenAI.
Embeddings создаются отдельно через OpenAITextEmbedder.
"""

from __future__ import annotations

import logging
from typing import Any

from haystack import Document
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack_integrations.components.retrievers.pinecone import (
    PineconeEmbeddingRetriever,
)
from haystack_integrations.document_stores.pinecone import (
    PineconeDocumentStore,
)
from pinecone import Pinecone

logger = logging.getLogger(__name__)


class UserDocumentsStore:
    """Сохраняет и ищет документы пользователей в Pinecone.

    Использует отдельный namespace для документов пользователей
    (отличается от namespace персональной памяти VPg06).

    Не создаёт embeddings — они должны быть уже в Document.
    Не использует локальные модели.
    """

    def __init__(
        self,
        api_key: str,
        index_name: str,
        namespace: str,
        dimension: int,
    ) -> None:
        """Инициализирует хранилище документов.

        Args:
            api_key: Ключ API Pinecone.
            index_name: Имя индекса Pinecone.
            namespace: Namespace для документов пользователей.
            dimension: Размерность embedding.

        Raises:
            ValueError: Если параметры некорректны или index не найден.
        """
        # ------------------------------------------------------------------
        # 1. Валидация параметров
        # ------------------------------------------------------------------
        for name, value in (
            ("api_key", api_key),
            ("index_name", index_name),
            ("namespace", namespace),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Не задан обязательный параметр: {name}")

        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(
                "Параметр dimension должен быть положительным целым числом"
            )

        # ------------------------------------------------------------------
        # 2. Защита существующего index
        # ------------------------------------------------------------------
        self._pinecone = Pinecone(api_key=api_key)

        if not self._pinecone.has_index(index_name):
            raise ValueError(
                f"Pinecone index не найден: {index_name}. "
                "Автоматическое создание index запрещено."
            )

        # ------------------------------------------------------------------
        # 3. Создание document store
        # ------------------------------------------------------------------
        self._document_store = PineconeDocumentStore(
            api_key=Secret.from_token(api_key),
            index=index_name,
            namespace=namespace,
            dimension=dimension,
            show_progress=False,
        )

        # ------------------------------------------------------------------
        # 4. Создание retriever
        # ------------------------------------------------------------------
        self._retriever = PineconeEmbeddingRetriever(
            document_store=self._document_store,
        )

        # Сохраняем dimension для валидации
        self._dimension: int = dimension

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_document(doc: Document, dimension: int) -> None:
        """Проверяет Document перед записью.

        Args:
            doc: Document для проверки.
            dimension: Ожидаемая размерность embedding.

        Raises:
            ValueError: Если Document не соответствует требованиям.
        """
        # content — непустая строка
        content = doc.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "Document.content должен быть непустой строкой после strip()"
            )

        # embedding — не None, list, правильной длины
        embedding = doc.embedding
        if embedding is None:
            raise ValueError("Document.embedding не должен быть None")
        if not isinstance(embedding, list):
            raise ValueError("Document.embedding должен быть list")
        if len(embedding) != dimension:
            raise ValueError(
                f"Длина embedding ({len(embedding)}) не совпадает "
                f"с dimension ({dimension})"
            )

        # meta — обязательные поля
        meta = doc.meta or {}

        source_type = meta.get("source_type")
        if source_type != "uploaded_document":
            raise ValueError(
                'Document.meta["source_type"] должен быть "uploaded_document"'
            )

        for field in ("user_id", "file_id", "filename"):
            value = meta.get(field)
            if not isinstance(value, str) or not value.strip():
                # Пытаемся преобразовать в str
                try:
                    str_val = str(value).strip()
                except Exception:
                    str_val = ""
                if not str_val:
                    raise ValueError(
                        f'Document.meta["{field}"] должен быть непустой строкой'
                    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_documents(self, documents: list[Document]) -> int:
        """Сохраняет список Document'ов в Pinecone.

        Args:
            documents: Список Document'ов для сохранения.
                Каждый Document должен содержать:
                - content: непустая строка
                - embedding: list[float] правильной длины
                - meta: source_type, user_id, file_id, filename

        Returns:
            Количество записанных Document'ов.

        Raises:
            ValueError: Если любой Document не проходит валидацию.
            Exception: Ошибка записи в Pinecone.
        """
        if not documents:
            return 0

        # Валидация каждого документа
        for i, doc in enumerate(documents):
            try:
                self._validate_document(doc, self._dimension)
            except ValueError as exc:
                raise ValueError(
                    f"Document[{i}]: {exc}"
                ) from exc

        # Запись в Pinecone
        count = self._document_store.write_documents(
            documents,
            policy=DuplicatePolicy.OVERWRITE,
        )

        logger.info(
            "Documents saved | count=%d | namespace=%s",
            count,
            self._document_store.namespace,
        )

        return count

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[Document]:
        """Извлекает релевантные Document'ы из Pinecone.

        Поиск ограничивается:
        - user_id = текущий пользователь
        - source_type = "uploaded_document"

        Args:
            user_id: Идентификатор пользователя.
            query_embedding: Embedding запроса (через ProxyAPI).
            top_k: Количество возвращаемых Document'ов.

        Returns:
            Список релевантных Document'ов.

        Raises:
            ValueError: Если параметры некорректны.
            Exception: Ошибка retrieval.
        """
        # ------------------------------------------------------------------
        # 1. Валидация параметров
        # ------------------------------------------------------------------
        user_id_str = str(user_id).strip()
        if not user_id_str:
            raise ValueError("user_id должен быть непустой строкой")

        if not isinstance(query_embedding, list):
            raise ValueError("query_embedding должен быть list")

        if len(query_embedding) != self._dimension:
            raise ValueError(
                f"Длина query_embedding ({len(query_embedding)}) не совпадает "
                f"с dimension ({self._dimension})"
            )

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k должен быть положительным целым числом")

        # ------------------------------------------------------------------
        # 2. Retrieval
        # ------------------------------------------------------------------
        # Haystack filter syntax (см. docs.haystack.deepset.ai/docs/metadata-filtering):
        # Pinecone-style filters ($eq) в PineconeEmbeddingRetriever не валидны.
        filters = {
            "operator": "AND",
            "conditions": [
                {
                    "field": "meta.user_id",
                    "operator": "==",
                    "value": user_id_str,
                },
                {
                    "field": "meta.source_type",
                    "operator": "==",
                    "value": "uploaded_document",
                },
            ],
        }

        result = self._retriever.run(
            query_embedding=query_embedding,
            filters=filters,
            top_k=top_k,
        )

        documents = result.get("documents", [])

        logger.info(
            "Documents retrieved | count=%d | user_id=%s",
            len(documents),
            user_id_str,
        )

        return documents
