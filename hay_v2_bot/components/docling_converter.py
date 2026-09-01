"""
DoclingDocumentConverter — конвертация файлов в Haystack Documents.

Использует Docling для парсинга PDF, DOCX, PPTX, XLSX, HTML, MD, TXT
и других поддерживаемых форматов. Экспортирует документы в формате
DOC_CHUNKS для дальнейшей обработки.

Правила metadata для каждого Document (chunk):
    {
        "source_type": "uploaded_document",
        "user_id": str(user_id),
        "file_id": str(telegram_file_id),
        "filename": str(filename),
        "chunk_index": int,
        "page_number": int | None,
        "created_at": ISO-8601 timestamp,
        "dl_meta": { ... }  # Docling grounding metadata (сохраняется)
    }
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from haystack import Document
from haystack_integrations.components.converters.docling import (
    DoclingConverter,
    ExportType,
)
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.chunking import DocChunk, HierarchicalChunker
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption

logger = logging.getLogger(__name__)

# Поддерживаемые расширения файлов (нижний регистр)
SUPPORTED_EXTENSIONS: set[str] = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".html",
    ".htm",
    ".md",
    ".txt",
}


class DoclingDocumentConverter:
    """Конвертирует файлы (PDF, DOCX и др.) в список Haystack Document.

    Использует Docling для извлечения структурированного текста
    и автоматической разбивки на chunks через ExportType.DOC_CHUNKS.
    """

    def __init__(self) -> None:
        """Инициализирует Docling DocumentConverter.

        Создаёт один экземпляр с export_type=DOC_CHUNKS для
        автоматической chunking при конвертации.

        PyPdfiumDocumentBackend выбран как надёжный PDF backend
        для Windows-окружения. Используется только для PDF
        и не влияет на DOCX, PPTX, XLSX и другие форматы.

        HierarchicalChunker используется вместо default HybridChunker,
        чтобы не загружать Hugging Face tokenizer для token-aware chunking.
        Embeddings в VPg07 создаются только через ProxyAPI.
        """
        # PyPdfiumDocumentBackend: надёжный PDF backend для Windows
        core_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    backend=PyPdfiumDocumentBackend,
                ),
            },
        )
        self._converter = DoclingConverter(
            converter=core_converter,
            export_type=ExportType.DOC_CHUNKS,
            chunker=HierarchicalChunker(),  # HierarchicalChunker без HF tokenizer
        )

    def convert_file(
        self,
        file_path: str,
        metadata: dict[str, Any],
    ) -> list[Document]:
        """Конвертирует локальный файл в список Haystack Document.

        Выполняет:
        1. Валидацию пути и расширения файла.
        2. Валидацию обязательных полей metadata (user_id, file_id, filename).
        3. Конвертацию через Docling (ExportType.DOC_CHUNKS).
        4. Обогащение metadata каждого chunk.
        5. Извлечение page_number из dl_meta.

        Args:
            file_path: Путь к файлу на локальной файловой системе.
            metadata: Словарь метаданных. Обязательные ключи:
                - user_id: str (идентификатор пользователя)
                - file_id: str (Telegram file_id)
                - filename: str (имя файла)
                Дополнительно: source_type, created_at (ISO-8601).

        Returns:
            Список Document'ов с извлечённым текстом и обогащённой
            metadata.

        Raises:
            FileNotFoundError: Если файл не найден по указанному пути.
            ValueError: Если расширение не поддерживается или
                отсутствуют обязательные поля metadata.
            Exception: Ошибка конвертации Docling (пробрасывается
                после логирования контекста без секретов).

        Пример:
            >>> converter = DoclingDocumentConverter()
            >>> docs = converter.convert_file(
            ...     file_path="/tmp/report.pdf",
            ...     metadata={
            ...         "user_id": "12345",
            ...         "file_id": "AGAdAgL...",
            ...         "filename": "report.pdf",
            ...     },
            ... )
            >>> len(docs)
            5
        """
        # ------------------------------------------------------------------
        # 1. Валидация пути файла
        # ------------------------------------------------------------------
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Файл не найден: {file_path}. "
                "Проверьте, что файл существует и путь корректен."
            )

        # ------------------------------------------------------------------
        # 2. Валидация расширения
        # ------------------------------------------------------------------
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Формат '{ext}' не поддерживается. "
                f"Поддерживаемые расширения: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        # ------------------------------------------------------------------
        # 3. Валидация обязательных полей metadata
        # ------------------------------------------------------------------
        required_keys = ("user_id", "file_id", "filename")
        for key in required_keys:
            value = metadata.get(key)
            if not value:
                raise ValueError(
                    f"Отсутствует или пустое обязательное поле metadata: {key}"
                )

        # ------------------------------------------------------------------
        # 4. Подготовка enriched metadata
        # ------------------------------------------------------------------
        enriched_metadata: dict[str, Any] = {}

        # source_type: всегда "uploaded_document"
        enriched_metadata["source_type"] = "uploaded_document"

        # user_id, file_id, filename — преобразуем в str
        enriched_metadata["user_id"] = str(metadata["user_id"])
        enriched_metadata["file_id"] = str(metadata["file_id"])
        enriched_metadata["filename"] = str(metadata["filename"])

        # chunk_index и page_number будут установлены для каждого chunk
        # created_at: используем существующее или генерируем
        existing_created_at = metadata.get("created_at")
        if existing_created_at and isinstance(existing_created_at, str) and existing_created_at.strip():
            enriched_metadata["created_at"] = existing_created_at
        else:
            enriched_metadata["created_at"] = datetime.now(timezone.utc).isoformat()

        # ------------------------------------------------------------------
        # 5. Конвертация через Docling
        # ------------------------------------------------------------------
        logger.info(
            "Docling conversion started | file=%s | user_id=%s",
            enriched_metadata.get("filename"),
            enriched_metadata.get("user_id"),
        )

        try:
            result = self._converter.run(
                paths=[path],
                meta=enriched_metadata,
            )
        except Exception as exc:
            logger.error(
                "Docling conversion failed | file=%s | user_id=%s | error=%s",
                enriched_metadata.get("filename"),
                enriched_metadata.get("user_id"),
                type(exc).__name__,
            )
            raise

        # ------------------------------------------------------------------
        # 6. Обработка результата
        # ------------------------------------------------------------------
        documents: list[Document] = result.get("documents", [])

        if not documents:
            logger.warning(
                "Docling returned no documents | file=%s | user_id=%s",
                enriched_metadata.get("filename"),
                enriched_metadata.get("user_id"),
            )
            return []

        # ------------------------------------------------------------------
        # 7. Обогащение metadata каждого chunk
        # ------------------------------------------------------------------
        enriched_documents: list[Document] = []

        for chunk_index, doc in enumerate(documents):
            # Копируем metadata Docling (включая dl_meta), не заменяем целиком
            doc_meta: dict[str, Any] = dict(doc.meta) if doc.meta else {}

            # Добавляем/переопределяем обязательные поля
            doc_meta["source_type"] = "uploaded_document"
            doc_meta["user_id"] = enriched_metadata["user_id"]
            doc_meta["file_id"] = enriched_metadata["file_id"]
            doc_meta["filename"] = enriched_metadata["filename"]
            doc_meta["chunk_index"] = chunk_index
            doc_meta["created_at"] = enriched_metadata["created_at"]

            # ------------------------------------------------------------------
            # 8. Извлечение page_number из dl_meta
            # ------------------------------------------------------------------
            page_number = self._extract_page_number(doc_meta)
            doc_meta["page_number"] = page_number

            # ------------------------------------------------------------------
            # 9. Создание итогового Document
            # ------------------------------------------------------------------
            enriched_doc = Document(
                id=doc.id,
                content=doc.content,
                meta=doc_meta,
                embedding=doc.embedding,
                score=doc.score,
            )
            enriched_documents.append(enriched_doc)

        logger.info(
            "Docling conversion completed | file=%s | user_id=%s | chunks=%d",
            enriched_metadata.get("filename"),
            enriched_metadata.get("user_id"),
            len(enriched_documents),
        )

        return enriched_documents

    @staticmethod
    def _extract_page_number(doc_meta: dict[str, Any]) -> int | None:
        """Извлекает номер страницы из Docling metadata dl_meta.

        Алгоритм:
        1. Получает dl_meta (парсит JSON если строка).
        2. Создаёт DocChunk.model_validate(dl_meta).
        3. Проходит по chunk.meta.doc_items → prov → page_no.
        4. Собирает уникальные page_no.
        5. Если ровно один уникальный номер — возвращает int.
        6. Иначе — None.
        7. При любой ошибке — None (тихий fallback).
        8. Fallback: проверяет верхнеуровневые ключи page_number, page_no, page, pageno.

        Args:
            doc_meta: Метаданные Document'а, полученные от Docling.

        Returns:
            Номер страницы (int) или None, если определить невозможно.
        """
        try:
            dl_meta = doc_meta.get("dl_meta")
            if not dl_meta:
                pass  # Переходим к fallback
            elif isinstance(dl_meta, str):
                import json

                try:
                    dl_meta = json.loads(dl_meta)
                except (json.JSONDecodeError, TypeError):
                    pass  # Переходим к fallback
            elif not isinstance(dl_meta, dict):
                pass  # Переходим к fallback
            else:
                # Пытаемся создать DocChunk из dl_meta
                try:
                    chunk = DocChunk.model_validate(dl_meta)

                    if hasattr(chunk, "meta") and chunk.meta:
                        provenance_pages: set[int] = set()

                        # Проходим по doc_items
                        doc_items = getattr(chunk.meta, "doc_items", None)
                        if doc_items:
                            for doc_item in doc_items:
                                prov_list = getattr(doc_item, "prov", None)
                                if prov_list:
                                    for prov in prov_list:
                                        page_no = getattr(prov, "page_no", None)
                                        if page_no is not None:
                                            try:
                                                provenance_pages.add(int(page_no))
                                            except (ValueError, TypeError):
                                                pass

                        # Возвращаем результат
                        if len(provenance_pages) == 1:
                            return next(iter(provenance_pages))
                        # 0 страниц или несколько разных — None
                        return None

                except Exception:
                    pass  # DocChunk не валиден — переходим к fallback

            # === Fallback: верхнеуровневые ключи ===
            # Проверяем, что dl_meta (возможно, распарсенная) — dict
            if not isinstance(dl_meta, dict):
                return None

            for key in ("page_number", "page_no", "page", "pageno"):
                page_no = dl_meta.get(key)
                if page_no is not None:
                    try:
                        return int(page_no)
                    except (ValueError, TypeError):
                        break

        except Exception:
            # Никогда не выбрасываем исключение
            pass

        return None
