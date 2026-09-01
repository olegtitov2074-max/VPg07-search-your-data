"""
TelegramFileHandler — обработка файлов из Telegram.

Валидирует имена файлов, определяет форматы, создаёт безопасные
временные пути для дальнейшей обработки через Docling.

Не использует Telegram API, не скачивает файлы, не обращается
к внешним сервисам.
"""

from __future__ import annotations

import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Поддерживаемые расширения файлов (нижний регистр)
# ---------------------------------------------------------------------------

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


class TelegramFileHandler:
    """Обрабатывает файлы из Telegram: валидация, определение формата, временные пути.

    Гарантии безопасности:
    - Не использует исходное filename как имя создаваемого файла.
    - Создаёт уникальные пути через UUID4.
    - Защищает от path traversal.
    - Не создаёт папку в __init__.
    """

    def __init__(self, temp_dir: str | None = None) -> None:
        """Инициализирует обработчик файлов.

        Args:
            temp_dir: Директория для временных файлов.
                Если не передана — используется
                <system-temp>/vpg07_uploaded_documents.
        """
        if temp_dir is not None:
            self._temp_dir: Path = Path(temp_dir)
        else:
            self._temp_dir = (
                Path(tempfile.gettempdir()) / "vpg07_uploaded_documents"
            )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_filename(self, filename: str) -> bool:
        """Проверяет, что имя файла безопасно и формат поддерживается.

        Возвращает True только если все условия выполнены:
        - filename — непустая строка после strip();
        - нет path traversal ("..");
        - нет "/" или "\\";
        - Path(filename).name == filename (без путей);
        - имя не равно "." или "..";
        - get_file_extension(filename) возвращает допустимое расширение;
        - имя файла до расширения не пустое.

        Args:
            filename: Имя файла из Telegram.

        Returns:
            True, если имя валидно и формат поддерживается.
            False для любых некорректных входных данных (без исключений).
        """
        try:
            if not isinstance(filename, str):
                return False

            cleaned = filename.strip()
            if not cleaned:
                return False

            # Защита от path traversal
            if ".." in cleaned:
                return False

            # Запрет path separator
            if "/" in cleaned or chr(92) in cleaned:
                return False

            # Запрет "." и ".."
            if cleaned in (".", ".."):
                return False

            # Имя не должно содержать путей
            if Path(cleaned).name != cleaned:
                return False

            # Проверка расширения
            ext = self.get_file_extension(cleaned)
            if ext is None:
                return False

            # Имя файла до расширения не должно быть пустым
            stem = Path(cleaned).stem
            if not stem or not stem.strip():
                return False

            return True

        except Exception:
            # Любая непредвиденная ошибка — считаем имя невалидным
            return False

    def get_file_extension(self, filename: str) -> str | None:
        """Извлекает нормализованное расширение файла.

        Возвращает расширение в lowercase с точкой (напр. ".pdf")
        или None для:
        - пустой строки;
        - строки из пробелов;
        - имени без расширения;
        - имени вида ".env" (скрытый файл без обычного basename);
        - неподдерживаемого расширения.

        Args:
            filename: Имя файла.

        Returns:
            Расширение с точкой в lowercase или None.
        """
        try:
            if not isinstance(filename, str):
                return None

            cleaned = filename.strip()
            if not cleaned:
                return None

            path = Path(cleaned)
            ext = path.suffix.lower()

            # Скрытые файлы без обычного basename (например ".env")
            # Path(".env").suffix == ".env", но stem == ""
            if ext and not path.stem:
                return None

            if ext not in SUPPORTED_EXTENSIONS:
                return None

            return ext

        except Exception:
            return None

    # ------------------------------------------------------------------
    # Temp path
    # ------------------------------------------------------------------

    def create_temp_path(self, filename: str) -> str:
        """Создаёт безопасный уникальный путь для временного файла.

        Алгоритм:
        1. Валидирует имя файла через validate_filename().
           При ошибке — ValueError.
        2. Создаёт базовую директорию (mkdir parents=True, exist_ok=True).
        3. Генерирует уникальный путь:
           <temp_dir>/<uuid4.hex><extension>
        4. Возвращает str пути.

        Файл НЕ создаётся, НЕ записывается и НЕ удаляется.

        Args:
            filename: Имя файла из Telegram.

        Returns:
            Безопасный путь к временному файлу.

        Raises:
            ValueError: Если имя файла невалидно.
        """
        if not self.validate_filename(filename):
            raise ValueError("Недопустимое имя или формат файла")

        # Создаём директорию при первом запросе пути
        self._temp_dir.mkdir(parents=True, exist_ok=True)

        # Уникальное имя на основе UUID4 + нормализованное расширение
        ext = self.get_file_extension(filename)  # type: ignore[union-attr]
        unique_name = f"{uuid.uuid4().hex}{ext}"
        temp_path = self._temp_dir / unique_name

        return str(temp_path)
