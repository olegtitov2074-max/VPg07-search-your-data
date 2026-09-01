"""
IngestionPipeline — pipeline для загрузки документов в Pinecone.

Схема pipeline:
    DoclingConverter(export_type=DOC_CHUNKS)
    -> metadata enrichment
    -> OpenAIDocumentEmbedder через ProxyAPI
    -> DocumentWriter
    -> Pinecone documents namespace
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import logging

from haystack import Document
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.utils import Secret

from hay_v2_bot.components.docling_converter import DoclingDocumentConverter
from hay_v2_bot.components.document_store import UserDocumentsStore
from hay_v2_bot.components.summarizer import DocumentSummarizer

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Haystack Pipeline для загрузки документов в Pinecone.

    Выполняет:
    1. Конвертацию файла через Docling
    2. Обогащение metadata (user_id, file_id, filename, chunk_index)
    3. Создание embeddings через ProxyAPI
    4. Запись в Pinecone documents namespace
    5. Генерацию one-sentence summary

    api_key используется только для ProxyAPI/OpenAI-compatible requests,
    pinecone_api_key используется только для PineconeDocumentStore.
    embedding_model используется только для OpenAIDocumentEmbedder,
    а chat_model — только для DocumentSummarizer / OpenAIChatGenerator.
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
    ) -> None:
        """Инициализирует ingestion pipeline.

        Args:
            api_key: Ключ API ProxyAPI.
            pinecone_api_key: Ключ API Pinecone.
            index_name: Имя индекса Pinecone.
            namespace: Namespace для документов пользователей.
            embedding_model: Модель embedding через ProxyAPI.
            chat_model: Модель chat для DocumentSummarizer.
            api_base_url: Base URL ProxyAPI.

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

        # Сохраняем для ленивого создания UserDocumentsStore
        self._api_key: str = api_key
        self._pinecone_api_key: str = pinecone_api_key
        self._index_name: str = index_name
        self._namespace: str = namespace

        # Сохраняем chat_model для DocumentSummarizer
        self._chat_model: str = chat_model

        # Создаём компоненты
        self._converter = DoclingDocumentConverter()

        self._embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token(api_key),
            model=embedding_model,
            api_base_url=api_base_url,
        )

        self._summarizer = DocumentSummarizer(
            api_key=api_key,
            model=chat_model,
            api_base_url=api_base_url,
        )

        # UserDocumentsStore создаётся лениво в _get_documents_store
        self._documents_store: UserDocumentsStore | None = None

    # ------------------------------------------------------------------
    # Lazy Documents Store
    # ------------------------------------------------------------------

    def _get_documents_store(self, dimension: int) -> UserDocumentsStore:
        """Лениво создаёт UserDocumentsStore с фактической dimension.

        Args:
            dimension: Размерность embedding, полученная из валидированного
                embedding первого документа.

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
    # Main ingestion
    # ------------------------------------------------------------------

    def ingest_file(
        self,
        file_path: str,
        user_id: str,
        telegram_file_id: str,
        filename: str,
    ) -> dict:
        """Загружает файл в Pinecone: конвертация -> embedding -> upsert -> summary.

        Args:
            file_path: Путь к файлу на диске.
            user_id: Идентификатор пользователя.
            telegram_file_id: Telegram file_id файла.
            filename: Имя файла.

        Returns:
            Словарь с результатами:
            {
                "status": "success" | "empty",
                "filename": str,
                "documents_count": int,
                "saved_count": int,
                "summary": str,
            }

        Raises:
            ValueError: Если параметры некорректны или embedding невалиден.
            Exception: Ошибки Docling, embedder, Pinecone или summarizer
                (пробрасываются после логирования).
        """
        # ------------------------------------------------------------------
        # 1. Валидация входных параметров
        # ------------------------------------------------------------------
        for name, value in (
            ("file_path", file_path),
            ("user_id", user_id),
            ("telegram_file_id", telegram_file_id),
            ("filename", filename),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Не задан обязательный параметр: {name}")

        user_id_str = str(user_id).strip()
        telegram_file_id_str = str(telegram_file_id).strip()
        filename_str = str(filename).strip()

        # ------------------------------------------------------------------
        # 2. Создание metadata
        # ------------------------------------------------------------------
        metadata: dict[str, Any] = {
            "source_type": "uploaded_document",
            "user_id": user_id_str,
            "file_id": telegram_file_id_str,
            "filename": filename_str,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        # ------------------------------------------------------------------
        # 3. Конвертация через Docling
        # ------------------------------------------------------------------
        logger.info(
            "Ingestion started | file=%s | user_id=%s",
            filename_str,
            user_id_str,
        )

        try:
            documents = self._converter.convert_file(
                file_path=file_path,
                metadata=metadata,
            )
        except Exception as exc:
            logger.error(
                "Ingestion failed at conversion | file=%s | user_id=%s | "
                "error_type=%s",
                filename_str,
                user_id_str,
                type(exc).__name__,
            )
            raise

        # ------------------------------------------------------------------
        # 4. Проверка результата конвертации
        # ------------------------------------------------------------------
        if not documents:
            logger.info(
                "Ingestion empty | file=%s | user_id=%s | reason=no_chunks",
                filename_str,
                user_id_str,
            )
            return {
                "status": "empty",
                "filename": filename_str,
                "documents_count": 0,
                "saved_count": 0,
                "summary": "Документ не содержит извлечённого текста.",
            }

        # ------------------------------------------------------------------
        # 5. Создание embeddings
        # ------------------------------------------------------------------
        try:
            embedding_result = self._embedder.run(documents=documents)
        except Exception as exc:
            logger.error(
                "Ingestion failed at embedding | file=%s | user_id=%s | "
                "error_type=%s",
                filename_str,
                user_id_str,
                type(exc).__name__,
            )
            raise

        embedded_documents: list[Document] = embedding_result.get(
            "documents", []
        )

        # ------------------------------------------------------------------
        # 6. Проверка результата embedding
        # ------------------------------------------------------------------
        if not embedded_documents:
            logger.info(
                "Ingestion empty | file=%s | user_id=%s | reason=no_embedded",
                filename_str,
                user_id_str,
            )
            return {
                "status": "empty",
                "filename": filename_str,
                "documents_count": 0,
                "saved_count": 0,
                "summary": "Документ не содержит извлечённого текста.",
            }

        # ------------------------------------------------------------------
        # 7. Валидация embedding
        # ------------------------------------------------------------------
        first_doc = embedded_documents[0]
        first_embedding = first_doc.embedding

        if first_embedding is None:
            raise ValueError("Не удалось получить embedding для документа")

        if not isinstance(first_embedding, list):
            raise ValueError("Не удалось получить embedding для документа")

        embedding_dimension = len(first_embedding)

        if embedding_dimension <= 0:
            raise ValueError("Получен пустой embedding для документа")

        # ------------------------------------------------------------------
        # 8. Upsert в Pinecone
        # ------------------------------------------------------------------
        documents_store = self._get_documents_store(
            dimension=embedding_dimension,
        )

        try:
            saved_count = documents_store.save_documents(
                embedded_documents,
            )
        except Exception as exc:
            logger.error(
                "Ingestion failed at storage | file=%s | user_id=%s | "
                "error_type=%s",
                filename_str,
                user_id_str,
                type(exc).__name__,
            )
            raise

        # ------------------------------------------------------------------
        # 9. Summary
        # ------------------------------------------------------------------
        try:
            summary = self._summarizer.summarize(embedded_documents)
        except Exception as exc:
            logger.error(
                "Ingestion failed at summary | file=%s | user_id=%s | "
                "error_type=%s",
                filename_str,
                user_id_str,
                type(exc).__name__,
            )
            raise

        # ------------------------------------------------------------------
        # 10. Результат
        # ------------------------------------------------------------------
        logger.info(
            "Ingestion completed | file=%s | user_id=%s | "
            "documents=%d | saved=%d",
            filename_str,
            user_id_str,
            len(embedded_documents),
            saved_count,
        )

        return {
            "status": "success",
            "filename": filename_str,
            "documents_count": len(embedded_documents),
            "saved_count": saved_count,
            "summary": summary,
        }
