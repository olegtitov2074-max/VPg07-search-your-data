"""
Haystack Personal Assistant — контекстная память.

Правила сохранения в Pinecone:
- В Pinecone сохраняется только исходный user_message.
- bot_response, tool outputs, system prompt и служебные сообщения НЕ сохраняются.
- Pinecone namespace: PINECONE_MEMORY_NAMESPACE.
- Retrieval обязательно ограничивается user_id и type=user_message.
"""

import os
import uuid
from datetime import datetime, timezone

import pinecone as pinecone_sdk
import requests
from dotenv import load_dotenv
from haystack.dataclasses import ChatMessage, Document, ImageContent
from haystack.utils import Secret
from haystack.tools import tool

from haystack.components.agents import Agent
from haystack.components.embedders import OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore
from loguru import logger

# ---------------------------------------------------------------------------
# Загрузка переменных окружения
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Безопасная конфигурация
# ---------------------------------------------------------------------------

_REQUIRED_VARS = [
    "PROXYAPI_KEY",
    "LLM_BASE_URL",
    "EMBEDDING_MODEL",
    "CHAT_MODEL",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "PINECONE_MEMORY_NAMESPACE",
]


def _get_env(name: str) -> str:
    """Возвращает значение переменной окружения или вызывает ValueError."""
    value = os.environ.get(name)
    if not value:
        raise ValueError(
            f"Отсутствует обязательная переменная окружения: {name}"
        )
    return value


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

PROXYAPI_KEY = _get_env("PROXYAPI_KEY")
LLM_BASE_URL = _get_env("LLM_BASE_URL")
EMBEDDING_MODEL = _get_env("EMBEDDING_MODEL")
CHAT_MODEL = _get_env("CHAT_MODEL")
PINECONE_API_KEY = _get_env("PINECONE_API_KEY")
PINECONE_INDEX_NAME = _get_env("PINECONE_INDEX_NAME")
PINECONE_MEMORY_NAMESPACE = _get_env("PINECONE_MEMORY_NAMESPACE")

# Порог проверки смыслового повтора
MEMORY_SIMILARITY_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# CatFactTool
# ---------------------------------------------------------------------------

CAT_FACT_URL = "https://catfact.ninja/fact?max_length=140"


@tool
def cat_fact() -> str:
    """Получить случайный интересный факт о кошках из API catfact.ninja.

    Возвращает текст факта о кошках. Если факт получить не удаётся,
    возвращает сообщение об ошибке.
    """
    logger.info("CatFactTool invoked")

    try:
        response = requests.get(CAT_FACT_URL, timeout=10)
        response.raise_for_status()
        data = response.json()
        fact = data.get("fact")

        if not fact:
            logger.info("CatFactTool failed")
            return "Не удалось получить факт о кошках."

        logger.info("CatFactTool completed")
        return fact

    except requests.RequestException:
        logger.info("CatFactTool failed")
        return "Не удалось получить факт о кошках."


# ---------------------------------------------------------------------------
# WeatherTool
# ---------------------------------------------------------------------------

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


@tool
def weather_tool(location: str) -> str:
    """Получить актуальную погоду для указанного города.

    Вызывай только для запросов о текущей погоде в конкретном городе.
    Не предназначен для исторической погоды, долгосрочных прогнозов
    или общих вопросов о климате.
    Если город неизвестен, верни понятное сообщение, чтобы агент
    попросил уточнить название.
    """
    logger.info("WeatherTool invoked | location={}", location)

    # --- Этап 1: Geocoding ---
    try:
        geo_resp = requests.get(
            GEOCODING_URL,
            params={"name": location, "count": 1, "language": "ru", "format": "json"},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()

        results = geo_data.get("results")
        if not results:
            logger.info("WeatherTool failed | stage=geocoding")
            return (
                f'Не удалось найти город "{location}". '
                f"Уточните название города или укажите страну."
            )

        place = results[0]
        resolved_name = place.get("name", location)
        country = place.get("country", "")
        latitude = place.get("latitude")
        longitude = place.get("longitude")
        timezone = place.get("timezone", "auto")

        logger.info(
            "WeatherTool geocoding completed | resolved_location={}, {}",
            resolved_name,
            country,
        )

    except requests.RequestException:
        logger.info("WeatherTool failed | stage=geocoding")
        return "Не удалось получить актуальную погоду. Попробуйте ещё раз позже."

    # --- Этап 2: Current weather ---
    try:
        weather_resp = requests.get(
            FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,apparent_temperature,"
                    "relative_humidity_2m,precipitation,weather_code,"
                    "wind_speed_10m"
                ),
                "timezone": "auto",
            },
            timeout=10,
        )
        weather_resp.raise_for_status()
        weather_data = weather_resp.json()

        current = weather_data.get("current")
        if not current:
            logger.info("WeatherTool failed | stage=forecast")
            return "Сервис погоды вернул некорректный ответ. Попробуйте ещё раз позже."

        temp = current.get("temperature_2m", "—")
        feels_like = current.get("apparent_temperature", "—")
        humidity = current.get("relative_humidity_2m", "—")
        precip = current.get("precipitation", "—")
        wind = current.get("wind_speed_10m", "—")
        wmo_code = current.get("weather_code", "—")

        result_text = (
            f"Город: {resolved_name}, {country}\n"
            f"Температура: {temp} °C\n"
            f"Ощущается как: {feels_like} °C\n"
            f"Влажность: {humidity}%\n"
            f"Осадки: {precip} мм\n"
            f"Ветер: {wind} км/ч\n"
            f"Погодный код WMO: {wmo_code}"
        )

        logger.info(
            "WeatherTool completed | location={}, {}",
            resolved_name,
            country,
        )
        return result_text

    except requests.RequestException:
        logger.info("WeatherTool failed | stage=forecast")
        return "Не удалось получить актуальную погоду. Попробуйте ещё раз позже."

    except (ValueError, KeyError):
        logger.info("WeatherTool failed | stage=forecast")
        return "Сервис погоды вернул некорректный ответ. Попробуйте ещё раз позже."


# ---------------------------------------------------------------------------
# DogImageTool
# ---------------------------------------------------------------------------

DOG_CEO_URL = "https://dog.ceo/api/breeds/image/random"


@tool
def get_random_dog_image() -> str:
    """Получает URL случайного изображения собаки из Dog CEO API.

    Используй этот инструмент, когда пользователь просит показать собаку,
    случайную собаку, фото собаки, фотографию собаки или картинку собаки.
    Инструмент возвращает только URL изображения.
    Не выдумывай ссылки на изображения самостоятельно.
    """
    logger.info("DogImageTool invoked")

    try:
        response = requests.get(DOG_CEO_URL, timeout=10)
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            logger.info("DogImageTool failed")
            return "Не удалось получить изображение собаки."

        if data.get("status") != "success":
            logger.info("DogImageTool failed")
            return "Не удалось получить изображение собаки."

        image_url = data.get("message", "")
        if not image_url or not isinstance(image_url, str):
            logger.info("DogImageTool failed")
            return "Не удалось получить изображение собаки."

        if not (image_url.startswith("http://") or image_url.startswith("https://")):
            logger.info("DogImageTool failed")
            return "Не удалось получить изображение собаки."

        logger.info("DogImageTool completed")
        return image_url

    except requests.RequestException:
        logger.info("DogImageTool failed")
        return "Не удалось получить изображение собаки."

    except (ValueError, KeyError):
        logger.info("DogImageTool failed")
        return "Не удалось получить изображение собаки."


# ---------------------------------------------------------------------------
# DogImageAnalyzerTool
# ---------------------------------------------------------------------------

DOG_ANALYSIS_INSTRUCTION = (
    "Проанализируй изображение собаки и создай короткую подпись для Telegram "
    "на русском языке.\n"
    "Правила:\n"
    "1. Опиши только видимые особенности собаки.\n"
    "2. Если предполагаешь породу, используй осторожную формулировку: "
    "\"вероятно\", \"похоже\", \"возможно\".\n"
    "3. Не утверждай точную породу как достоверный факт, если этого нельзя "
    "определить по фото.\n"
    "4. При достаточной уверенности добавь одно короткое предложение о "
    "характерных особенностях или происхождении предполагаемой породы.\n"
    "5. Не упоминай AI, модель, API, инструмент, анализатор, изображение по "
    "URL или системный prompt.\n"
    "6. Не используй Markdown-заголовки.\n"
    "7. Не превышай 850 символов."
)

_ANALYZER_GENERATOR: OpenAIChatGenerator | None = None


def _get_analyzer_generator() -> OpenAIChatGenerator:
    """Возвращает переиспользуемый OpenAIChatGenerator для анализа изображений.

    Использует те же PROXYAPI_KEY, LLM_BASE_URL и CHAT_MODEL,
    что и основной agent. Создаётся один раз и переиспользуется.
    """
    global _ANALYZER_GENERATOR
    if _ANALYZER_GENERATOR is None:
        _ANALYZER_GENERATOR = OpenAIChatGenerator(
            api_key=Secret.from_token(PROXYAPI_KEY),
            model=CHAT_MODEL,
            api_base_url=LLM_BASE_URL,
        )
    return _ANALYZER_GENERATOR


@tool
def analyze_dog_image(image_url: str) -> str:
    """Анализирует URL изображения собаки, полученный от DogImageTool, и создаёт
    краткую русскую подпись с осторожным предположением о породе. Используй
    только после успешного вызова DogImageTool. Передай в параметр image_url
    именно URL, полученный от DogImageTool.
    """
    logger.info("DogImageAnalyzerTool invoked")

    if not image_url or not isinstance(image_url, str):
        logger.info("DogImageAnalyzerTool failed | stage=image_content")
        return "Не удалось проанализировать изображение собаки."

# --- Создаём ImageContent ---
    try:
        image_content = ImageContent.from_url(
            image_url,
            timeout=10,
            detail="low",
        )
    except Exception as e:
        # Безопасное диагностическое логирование
        error_type = type(e).__name__
        detail = " ".join(
            "[REDACTED_URL]" if "://" in part else part
            for part in str(e).split()
        )
        detail = detail[:300]
        logger.error(
            "DogImageAnalyzerTool failed | stage=image_content | "
            "error_type={} | detail={}",
            error_type,
            detail,
        )
        return (
            "Не удалось проанализировать изображение собаки, "
            "но вот случайная фотография."
        )

    # --- Мультимодальный запрос через существующий generator ---
    try:
        message = ChatMessage.from_user(
            content_parts=[DOG_ANALYSIS_INSTRUCTION, image_content]
        )
        generator = _get_analyzer_generator()
        result = generator.run([message])
        replies = result.get("replies", [])
        if not replies or not replies[0].text:
            logger.info("DogImageAnalyzerTool failed | stage=response_parsing")
            return (
                "Не удалось проанализировать изображение собаки, "
                "но вот случайная фотография."
            )

        caption = replies[0].text.strip()

        # Ограничиваем длину caption (900 символов)
        if len(caption) > 900:
            caption = caption[:900].rstrip()

        logger.info("DogImageAnalyzerTool completed")
        return caption

    except Exception:
        logger.info("DogImageAnalyzerTool failed | stage=generation")
        return (
            "Не удалось проанализировать изображение собаки, "
            "но вот случайная фотография."
        )


# ---------------------------------------------------------------------------
# Haystack Personal Assistant
# ---------------------------------------------------------------------------


class HaystackPersonalAssistant:
    """Персональный Haystack Agent с Pinecone-контекстом пользователя."""

    def __init__(self) -> None:
        # Pinecone SDK client — для direct operations
        self._pinecone_client = pinecone_sdk.Pinecone(
            api_key=PINECONE_API_KEY
        )
        self._index = self._pinecone_client.index(PINECONE_INDEX_NAME)

        # Получаем фактические параметры index до создания Haystack store
        index_desc = self._pinecone_client.describe_index(PINECONE_INDEX_NAME)
        self.index_dimension = index_desc.dimension
        self.index_metric = index_desc.metric
        self.namespace = PINECONE_MEMORY_NAMESPACE

        # Haystack components
        self._embedder = OpenAITextEmbedder(
            api_key=Secret.from_token(PROXYAPI_KEY),
            model=EMBEDDING_MODEL,
            api_base_url=LLM_BASE_URL,
        )

        self._chat_generator = OpenAIChatGenerator(
            api_key=Secret.from_token(PROXYAPI_KEY),
            model=CHAT_MODEL,
            api_base_url=LLM_BASE_URL,
        )

        self._document_store = PineconeDocumentStore(
            api_key=Secret.from_token(PINECONE_API_KEY),
            index=PINECONE_INDEX_NAME,
            namespace=self.namespace,
            dimension=self.index_dimension,
        )

        self._retriever = PineconeEmbeddingRetriever(
            document_store=self._document_store,
        )

        self._agent: Agent | None = None

    # ------------------------------------------------------------------
    # Dimension validation
    # ------------------------------------------------------------------

    def validate_embedding_dimension(self) -> int:
        """Сравнивает реальную длину embedding с dimension Pinecone index.

        Создаёт короткое техническое embedding, получает dimension
        существующего Pinecone index через SDK и сравнивает значения.

        Returns:
            int: фактическая dimension index.

        Raises:
            ValueError: если dimension embedding и dimension index не совпадают.
        """
        # Создаём тестовое embedding
        test_text = "vpg06-dimension-validation-string"
        embedding_result = self._embedder.run(test_text)
        actual_embedding_dim = len(embedding_result["embedding"])

        # Получаем dimension и metric из Pinecone index через SDK
        index_desc = self._pinecone_client.describe_index(PINECONE_INDEX_NAME)
        index_dimension = index_desc.dimension
        index_metric = index_desc.metric

        # Валидация metric
        logger.info(
            "Index metric validation | metric={} | expected=cosine",
            index_metric,
        )
        if index_metric != "cosine":
            raise ValueError(
                f"Pinecone index должен использовать metric=cosine для cosine "
                f"similarity memory. Текущий metric: {index_metric}"
            )

        if actual_embedding_dim != index_dimension:
            raise ValueError(
                f"Несовпадение dimension: embedding={actual_embedding_dim}, "
                f"Pinecone index={index_dimension}. "
                f"Проверьте модель эмбеддинга и Pinecone index."
            )

        logger.info(
            "Dimension validation passed: {}",
            index_dimension,
        )
        return index_dimension

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_metadata(
        user_id: str,
        telegram_user: dict | None = None,
    ) -> dict:
        """Формирует metadata для Document."""
        metadata = {
            "type": "user_message",
            "user_id": user_id,
            "username": "",
            "first_name": "",
            "last_name": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if telegram_user:
            metadata["username"] = telegram_user.get("username", "")
            metadata["first_name"] = telegram_user.get("first_name", "")
            metadata["last_name"] = telegram_user.get("last_name", "")
        return metadata

    @staticmethod
    def _haystack_user_filter(user_id: str) -> dict:
        """Возвращает filter для Haystack Retriever.

        Этот формат используется в PineconeEmbeddingRetriever.run(filters=...).
        Metadata поля хранятся с префиксом meta.
        """
        return {
            "operator": "AND",
            "conditions": [
                {"field": "meta.user_id", "operator": "==", "value": user_id},
                {"field": "meta.type", "operator": "==", "value": "user_message"},
            ],
        }

    @staticmethod
    def _pinecone_user_filter(user_id: str) -> dict:
        """Возвращает filter для нативного Pinecone SDK.

        Этот формат используется в self._index.query(..., filter=...)
        и self._index.delete(..., filter=...).
        Metadata поля без префикса meta. — так как PineconeDocumentStore
        записывает metadata без префикса.
        """
        return {
            "user_id": {"$eq": user_id},
            "type": {"$eq": "user_message"},
        }

    # ------------------------------------------------------------------
    # Save with duplicate check
    # ------------------------------------------------------------------

    def save_user_message(
        self,
        user_id: str | int,
        user_message: str,
        telegram_user: dict | None = None,
    ) -> dict:
        """Сохраняет исходное user_message в Pinecone.

        Правило: сохраняется ТОЛЬКО исходный user_message.
        bot_response, tool outputs, system prompt и служебные
        сообщения НЕ сохраняются.

        Returns:
            dict — {"action": "inserted", "document_id": ..., "content_length": ...}
            или {"action": "skipped", "similarity_score": ..., "existing_document_id": ...}
        """
        user_id_str = str(user_id)
        clean_message = user_message.strip()

        if not clean_message:
            return {"action": "skipped", "reason": "empty_message"}

        # Создаём embedding
        embedding_result = self._embedder.run(clean_message)
        embedding = embedding_result["embedding"]

        # Проверка смыслового повтора через Pinecone SDK (прямой query с score)
        filter_spec = self._pinecone_user_filter(user_id_str)
        query_response = self._index.query(
            vector=embedding,
            top_k=1,
            namespace=self.namespace,
            filter=filter_spec,
            include_metadata=True,
        )

        if query_response.matches:
            best_match = query_response.matches[0]
            score = best_match.score
            if score >= MEMORY_SIMILARITY_THRESHOLD:
                logger.info(
                    "ContextSaver skipped | user_id={} | similarity_score={:.6f} | existing_document_id={}",
                    user_id_str,
                    score,
                    best_match.id,
                )
                return {
                    "action": "skipped",
                    "similarity_score": round(score, 4),
                    "existing_document_id": best_match.id,
                }

        # Сохраняем новый документ
        document_id = str(uuid.uuid4())
        metadata = self._build_metadata(user_id_str, telegram_user)
        document = Document(
            id=document_id,
            content=clean_message,
            embedding=embedding,
            meta=metadata,
        )

        self._document_store.write_documents([document])

        logger.info(
            "ContextSaver inserted | user_id={} | document_id={} | content_length={}",
            user_id_str,
            document_id,
            len(clean_message),
        )

        return {
            "action": "inserted",
            "document_id": document_id,
            "content_length": len(clean_message),
        }

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_context(
        self,
        user_id: str | int,
        query: str,
        top_k: int = 5,
    ) -> list[Document]:
        """Извлекает релевантный контекст из Pinecone для user_id.

        Retrieval обязательно ограничивается:
        - user_id = текущий user_id
        - type = user_message
        """
        user_id_str = str(user_id)

        # Создаём embedding для query
        embedding_result = self._embedder.run(query)
        query_embedding = embedding_result["embedding"]

        # Filter для native Pinecone SDK
        filter_spec = self._pinecone_user_filter(user_id_str)

        # Query Pinecone напрямую для полного контроля над results
        query_response = self._index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace=self.namespace,
            filter=filter_spec,
            include_metadata=True,
        )

        # Конвертируем в Haystack Documents
        documents = []
        for match in query_response.matches:
            content = match.metadata.get("content", "") if match.metadata else ""
            doc = Document(
                id=match.id,
                content=content,
                embedding=None,
                meta=match.metadata or {},
            )
            documents.append(doc)

        logger.info(
            "ContextRetriever | user_id={} | results_count={}",
            user_id_str,
            len(documents),
        )

        return documents

    # ------------------------------------------------------------------
    # Document to string
    # ------------------------------------------------------------------

    @staticmethod
    def doc_to_string(documents: list[Document]) -> str:
        """Преобразует список Documents в краткий блок контекста.

        - Только Document.content.
        - Без metadata, IDs, JSON, системных инструкций.
        - Ограничение ~4000 символов.
        """
        if not documents:
            return ""

        contents = [doc.content for doc in documents if doc.content]
        if not contents:
            return ""

        context_parts = []
        for i, content in enumerate(contents, 1):
            context_parts.append(f"{i}. {content}")

        context = "\n".join(context_parts)

        # Ограничиваем размер
        if len(context) > 4000:
            context = context[:4000]
            context += "\n\n... (контекст обрезан)"

        return context

    # ------------------------------------------------------------------
    # Clear context
    # ------------------------------------------------------------------

    def clear_user_context(self, user_id: str | int) -> dict:
        """Удаляет документы только текущего пользователя.

        Удаление выполняется только в self.namespace.
        Использует нативный filter Pinecone SDK.
        Поскольку удаление в векторной БД может быть асинхронным,
        не утверждает, что все записи физически исчезли мгновенно.
        """
        user_id_str = str(user_id)
        filter_spec = self._pinecone_user_filter(user_id_str)

        # Удаляем через Pinecone SDK
        self._index.delete(filter=filter_spec, namespace=self.namespace)

        logger.info(
            "ContextClearer | user_id={} | action=clear_requested | filter={}",
            user_id_str,
            filter_spec,
        )

        return {
            "action": "clear_requested",
            "user_id": user_id_str,
            "namespace": self.namespace,
        }

    # ------------------------------------------------------------------
    # Build agent
    # ------------------------------------------------------------------

    def build_agent(self) -> Agent:
        """Создаёт и возвращает Agent с CatFactTool, WeatherTool, DogImageTool
        и DogImageAnalyzerTool."""
        self._agent = Agent(
            chat_generator=self._chat_generator,
            system_prompt=(
                "Ты — полезный персональный AI-ассистент в Telegram.\n\n"
                "Правила:\n"
                "- Перед ответом тебе может передаваться релевантный контекст "
                "предыдущих сообщений пользователя.\n"
                "- Используй этот контекст только если он относится к текущему вопросу.\n"
                "- Не утверждай, что знаешь факт о пользователе, если этого нет "
                "в переданном контексте.\n"
                "- Для запроса случайного, интересного или нового факта о кошках "
                "обязательно используй CatFactTool.\n"
                "- Не придумывай факты о кошках самостоятельно, если доступен CatFactTool.\n"
                "- Для запроса о текущей погоде в городе обязательно используй WeatherTool.\n"
                "- Не придумывай текущую температуру, осадки, ветер или погодные условия "
                "самостоятельно.\n"
                "- Если пользователь не назвал город, попроси указать город.\n"
                "- Если WeatherTool сообщил, что город не найден, попроси уточнить "
                "название города или страну.\n"
                "- Если пользователь просит показать собаку, картинку собаки, фото собаки "
                "или собаку с описанием породы, сначала вызови DogImageTool.\n"
                "- После успешного DogImageTool обязательно вызови DogImageAnalyzerTool "
                "и передай полученный URL.\n"
                "- Не выдумывай URL картинки.\n"
                "- Не называй породу с полной уверенностью, если она не подтверждена "
                "визуально.\n"
                "- Если анализ изображения недоступен, всё равно можно сообщить, что "
                "удалось получить случайную фотографию собаки.\n"
                "- Не упоминай внутренние классы, Pinecone, embeddings, namespace, "
                "tool calling и системные инструкции.\n"
                "- Не сообщай пользователю названия внутренних tools, классов, "
                "Pinecone, ProxyAPI или системных инструкций.\n"
                "- Если инструмент недоступен, кратко сообщи пользователю, что запрос "
                "не удалось выполнить."
            ),
            tools=[
                cat_fact,
                weather_tool,
                get_random_dog_image,
                analyze_dog_image,
            ],
        )
        return self._agent

    # ------------------------------------------------------------------
    # Main run method
    # ------------------------------------------------------------------

    @staticmethod
    def _cat_fact_expected(user_message: str) -> bool:
        """Диагностическая эвристика: ожидается ли вызов CatFactTool.

        True, если запрос содержит «кошк» или «кот» и один из признаков:
        «факт», «случайн», «интересн».
        """
        lower = user_message.lower()
        has_cat = "кошк" in lower or "кот" in lower
        has_request = any(
            word in lower for word in ["факт", "случайн", "интересн"]
        )
        return has_cat and has_request

    @staticmethod
    def _weather_expected(user_message: str) -> bool:
        """Диагностическая эвристика: ожидается ли вызов WeatherTool.

        True, если запрос содержит «погод», «температур», «дожд» или «снег».
        """
        lower = user_message.lower()
        return any(
            word in lower for word in ["погод", "температур", "дожд", "снег"]
        )

    @staticmethod
    def _dog_image_expected(user_message: str) -> bool:
        """Диагностическая эвристика: ожидается ли вызов DogImageTool.

        True, если запрос содержит «собак», «пёс», «щен», «фото», «картинк»
        или «изображен».
        """
        lower = user_message.lower()
        return any(
            word in lower
            for word in ["собак", "пёс", "щен", "фото", "картинк", "изображен"]
        )

    @staticmethod
    def _dog_image_requested(user_message: str) -> bool:
        """Определяет, запрашивает ли пользователь изображение собаки.

        True, если user_message содержит слово о собаке («собак», «пёс», «щен»)
        И одновременно содержит признак запроса изображения/породы:
        «покажи», «фото», «фотограф», «картинк», «изображен» или «пород».
        """
        lower = user_message.lower()
        has_dog = any(word in lower for word in ["собак", "пёс", "щен"])
        has_image_request = any(
            word in lower
            for word in ["покажи", "фото", "фотограф", "картинк", "изображен", "пород"]
        )
        return has_dog and has_image_request

    # ------------------------------------------------------------------
    # Dog image workflow
    # ------------------------------------------------------------------

    def get_dog_image_with_analysis(self) -> dict:
        """Получает случайное изображение собаки и caption через существующие tools.

        Использует уже существующие get_random_dog_image() и analyze_dog_image().
        Не создаёт новых клиентов и не выполняет повторных API-запросов.

        Returns:
            dict:
            {
                "image_url": str | None,
                "image_caption": str | None,
                "error": str | None,
            }
        """
        logger.info("DogImageWorkflow started")

        # 1. Получаем URL изображения через существующий DogImageTool
        image_url = get_random_dog_image.invoke()

        # 2. Проверяем валидность URL
        if (
            not image_url
            or not isinstance(image_url, str)
            or not (image_url.startswith("http://") or image_url.startswith("https://"))
        ):
            logger.info("DogImageWorkflow failed | stage=dog_image_or_analysis")
            return {
                "image_url": None,
                "image_caption": None,
                "error": "Не удалось получить изображение собаки.",
            }

        # 3. Анализируем изображение через существующий DogImageAnalyzerTool
        caption = analyze_dog_image.invoke(image_url=image_url)

        # 4. Очищаем и ограничиваем caption
        if caption:
            caption = caption.strip()
            if len(caption) > 900:
                caption = caption[:900].rstrip()

        # 5. Fallback caption при пустом ответе или ошибке анализа
        if not caption or caption.startswith(
            "Не удалось проанализировать изображение собаки"
        ):
            caption = (
                "Вот случайная фотография собаки. "
                "Не удалось выполнить подробный анализ изображения."
            )

        logger.info(
            "DogImageWorkflow completed | has_image={} | has_caption={}",
            True,
            True,
        )
        return {
            "image_url": image_url,
            "image_caption": caption,
            "error": None,
        }

    def run(
        self,
        user_id: str | int,
        user_message: str,
        telegram_user: dict | None = None,
    ) -> dict:
        """Полный цикл: сохранение → retrieval → agent.

        Возвращает безопасный словарь с ответом агента и метаданными.
        """
        user_id_str = str(user_id)
        clean_message = user_message.strip()

        # a) Сохраняем сообщение
        save_result = self.save_user_message(user_id_str, clean_message)

    # b) Извлекаем контекст
        context_docs = self.retrieve_context(user_id_str, clean_message)
        context_text = self.doc_to_string(context_docs)

        # g) Проверка dog image workflow
        dog_image_requested = self._dog_image_requested(clean_message)

        if dog_image_requested:
            dog_result = self.get_dog_image_with_analysis()
            image_url = dog_result.get("image_url")
            image_caption = dog_result.get("image_caption")
            error = dog_result.get("error")

            if image_url:
                answer = image_caption or "Вот случайная фотография собаки."
            elif error:
                answer = error
            else:
                answer = "Не удалось получить изображение собаки. Попробуйте ещё раз позже."

            logger.info(
                "DogImageWorkflow result | user_id={} | has_image_url={} | has_image_caption={}",
                user_id_str,
                bool(image_url),
                bool(image_caption),
            )

            return {
                "answer": answer,
                "memory_action": save_result.get("action", "unknown"),
                "similarity_score": save_result.get("similarity_score"),
                "context_documents_count": len(context_docs),
                "image_url": image_url,
                "image_caption": image_caption,
                "cat_fact_expected": False,
                "weather_expected": False,
                "dog_image_expected": True,
            }

        # c) Формируем запрос для агента
        context_block = (
            context_text if context_text else "Контекст пока отсутствует"
        )
        agent_input = (
            f"Контекст пользователя:\n{context_block}\n\n"
            f"Текущий запрос пользователя:\n{clean_message}\n\n"
            f"Ответь полезно и кратко. "
            f"Если запрос требует специального инструмента, используй подходящий инструмент."
        )

        # d) Запускаем Agent
        logger.info(
            "AgentRun started | user_id={}",
            user_id_str,
        )
        logger.info(
            "AgentRun context retrieved | user_id={} | documents_count={}",
            user_id_str,
            len(context_docs),
        )

        # Ленивая инициализация agent
        if self._agent is None:
            self.build_agent()

        messages = [ChatMessage.from_user(agent_input)]
        result = self._agent.run(messages=messages)

        # e) Получаем финальный ответ
        answer = result["last_message"].text

        # f) Диагностические эвристики (не используются для routing)
        cat_fact_expected = self._cat_fact_expected(clean_message)
        weather_expected = self._weather_expected(clean_message)
        dog_image_expected = self._dog_image_expected(clean_message)

        logger.info(
            "AgentRun completed | user_id={} | memory_action={} | "
            "cat_fact_expected={} | weather_expected={} | dog_image_expected={}",
            user_id_str,
            save_result.get("action", "unknown"),
            cat_fact_expected,
            weather_expected,
            dog_image_expected,
        )

        return {
            "answer": answer,
            "memory_action": save_result.get("action", "unknown"),
            "similarity_score": save_result.get("similarity_score"),
            "context_documents_count": len(context_docs),
            "image_url": None,
            "image_caption": None,
            "cat_fact_expected": cat_fact_expected,
            "weather_expected": weather_expected,
            "dog_image_expected": dog_image_expected,
        }


# ---------------------------------------------------------------------------
# Manual test
# ---------------------------------------------------------------------------


def main() -> None:
    """Ручной тест контекстной памяти."""
    print("=" * 60)
    print("VPg06 Personal Assistant — Context Memory Test")
    print("=" * 60)

    # Выводим только небезопасную информацию
    print(f"Index name : {PINECONE_INDEX_NAME}")
    print(f"Namespace  : {PINECONE_MEMORY_NAMESPACE}")
    print(f"Embedding  : {EMBEDDING_MODEL}")
    print(f"Chat model : {CHAT_MODEL}")
    print("=" * 60)

    # Создаём ассистента
    assistant = HaystackPersonalAssistant()

    # Предупреждение перед тестом
    print(
        "Для чистого теста предварительно удалите demo-записи user_id=demo_user_vpg06 "
        "через clear_user_context()."
    )

    # Проверяем dimension
    print("\n[1] Validating embedding dimension...")
    dim = assistant.validate_embedding_dimension()
    print(f"     Dimension: {dim}")

    # Тестовый user_id
    test_user_id = "demo_user_vpg06"

    # Сохраняем первое сообщение
    print(f"\n[2] Saving: 'Я изучаю AI-консалтинг'")
    result1 = assistant.save_user_message(test_user_id, "Я изучаю AI-консалтинг")
    print(f"     action       : {result1.get('action')}")
    if result1.get("action") == "inserted":
        print(f"     document_id      : {result1.get('document_id')}")
        print(f"     content_length   : {result1.get('content_length')}")

    # Сохраняем похожее сообщение
    print(f"\n[3] Saving: 'Я обучаюсь AI-консалтингу'")
    result2 = assistant.save_user_message(test_user_id, "Я обучаюсь AI-консалтингу")
    print(f"     action              : {result2.get('action')}")
    if result2.get("action") == "skipped":
        print(f"     similarity_score    : {result2.get('similarity_score')}")
        print(f"     existing_document_id: {result2.get('existing_document_id')}")
    elif result2.get("action") == "inserted":
        print(f"     document_id      : {result2.get('document_id')}")
        print(f"     content_length   : {result2.get('content_length')}")

    # Retrieval
    print(f"\n[4] Retrieving context for: 'Чем занимается пользователь?'")
    docs = assistant.retrieve_context(test_user_id, "Чем занимается пользователь?")
    print(f"     documents_found: {len(docs)}")

    # Очистка и проверка
    print(f"\n[5] Clearing context for: {test_user_id}")
    clear_result = assistant.clear_user_context(test_user_id)
    print(f"     action     : {clear_result.get('action')}")
    print(f"     user_id    : {clear_result.get('user_id')}")
    print(f"     namespace  : {clear_result.get('namespace')}")

    # Повторный retrieval после очистки
    print(f"\n[6] Retrieving context after clear...")
    docs_after = assistant.retrieve_context(test_user_id, "Чем занимается пользователь?")
    print(f"     documents_found: {len(docs_after)}")

    # ====================================================================
    # Agent tests
    # ====================================================================
    print("\n" + "=" * 60)
    print("Agent Tests")
    print("=" * 60)

    # Инициализируем agent
    assistant.build_agent()

    # Тестовый user_id для agent
    agent_user_id = "demo_agent_vpg06"

    # [7] Agent text-response test
    print(f"\n[7] Agent text-response test")
    result_text = assistant.run(
        user_id=agent_user_id,
        user_message="Я изучаю AI-консалтинг. Чем мне может помочь персональный ассистент?",
    )
    print(f"     memory_action              : {result_text.get('memory_action')}")
    print(f"     context_documents_count    : {result_text.get('context_documents_count')}")
    print(f"     answer_length              : {len(result_text.get('answer', ''))}")

    # [8] Cat Fact Tool agent test
    print(f"\n[8] Cat Fact Tool agent test")
    result_fact = assistant.run(
        user_id=agent_user_id,
        user_message="Расскажи случайный факт о кошках",
    )
    print(f"     memory_action              : {result_fact.get('memory_action')}")
    print(f"     context_documents_count    : {result_fact.get('context_documents_count')}")
    print(f"     cat_fact_expected          : {result_fact.get('cat_fact_expected')}")
    print(f"     answer_length              : {len(result_fact.get('answer', ''))}")

    # ====================================================================
    # WeatherTool agent test
    # ====================================================================
    print("\n" + "=" * 60)
    print("WeatherTool Agent Test")
    print("=" * 60)

    weather_user_id = "demo_weather_vpg06"

    # [9] WeatherTool agent test
    print(f"\n[9] WeatherTool agent test")
    result_weather = assistant.run(
        user_id=weather_user_id,
        user_message="Какая сейчас погода в Москве?",
    )
    print(f"     memory_action              : {result_weather.get('memory_action')}")
    print(f"     context_documents_count    : {result_weather.get('context_documents_count')}")
    print(f"     weather_expected           : {result_weather.get('weather_expected')}")
    print(f"     answer_length              : {len(result_weather.get('answer', ''))}")

    # ====================================================================
    # DogImageTool agent test
    # ====================================================================
    print("\n" + "=" * 60)
    print("DogImageTool Agent Test")
    print("=" * 60)

    dog_user_id = "demo_dog_image_vpg06"

    # [10] Dog image tool agent test
    print(f"\n[10] Dog image tool agent test")
    result_dog = assistant.run(
        user_id=dog_user_id,
        user_message="Покажи случайную собаку",
    )
    print(f"     memory_action              : {result_dog.get('memory_action')}")
    print(f"     context_documents_count    : {result_dog.get('context_documents_count')}")
    print(f"     dog_image_expected         : {result_dog.get('dog_image_expected')}")
    print(f"     answer_length              : {len(result_dog.get('answer', ''))}")

    # ====================================================================
    # Dog image analysis agent test
    # ====================================================================
    print("\n" + "=" * 60)
    print("Dog Image Analysis Agent Test")
    print("=" * 60)

    dog_analysis_user_id = "demo_dog_analysis_vpg06"

    # [11] Dog image analysis agent test
    print(f"\n[11] Dog image analysis agent test")
    result_dog_analysis = assistant.run(
        user_id=dog_analysis_user_id,
        user_message=(
            "Покажи случайную собаку и кратко расскажи, "
            "какая это может быть порода."
        ),
    )
    print(f"     memory_action              : {result_dog_analysis.get('memory_action')}")
    print(f"     context_documents_count    : {result_dog_analysis.get('context_documents_count')}")
    print(f"     cat_fact_expected          : {result_dog_analysis.get('cat_fact_expected')}")
    print(f"     weather_expected           : {result_dog_analysis.get('weather_expected')}")
    print(f"     dog_image_expected         : {result_dog_analysis.get('dog_image_expected')}")
    print(f"     has_image_url              : {result_dog_analysis.get('image_url') is not None}")
    print(f"     has_image_caption          : {result_dog_analysis.get('image_caption') is not None}")
    print(f"     image_caption_length       : {len(result_dog_analysis.get('image_caption') or '')}")

    print("\n" + "=" * 60)
    print(
        "Test complete. Demo data for demo_user_vpg06, demo_agent_vpg06, "
        "demo_weather_vpg06, demo_dog_image_vpg06 and demo_dog_analysis_vpg06 "
        "not deleted. Remove manually via clear_user_context()."
    )
    print("=" * 60)


if __name__ == "__main__":
    main()