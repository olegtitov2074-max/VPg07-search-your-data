# ARCHITECTURE.md — VPg07 hay_v2_bot

## 1. Дерево hay_v2_bot

```
hay_v2_bot/
├── __init__.py
├── config.py              # Настройки из .env (Settings dataclass)
├── main.py                # Точка входа
├── README.md
├── ARCHITECTURE.md
├── components/
│   ├── __init__.py
│   ├── docling_converter.py  # DoclingDocumentConverter
│   ├── document_store.py     # UserDocumentsStore (Pinecone)
│   ├── file_handler.py       # TelegramFileHandler
│   ├── summarizer.py         # DocumentSummarizer
│   └── tools/
├── pipelines/
│   ├── __init__.py
│   ├── ingestion_pipeline.py   # IngestionPipeline
│   └── generation_pipeline.py  # DocumentsRAGPipeline
└── bot/
    ├── __init__.py
    └── telegram_bot.py         # VPg07TelegramBot
```

## 2. Роли компонентов

| Компонент | Класс | Назначение |
|-----------|-------|-----------|
| Конвертер | `DoclingDocumentConverter` | Конвертация PDF/DOCX → Haystack Document chunks |
| Обработчик файлов | `TelegramFileHandler` | Валидация имён, создание безопасных temp-путей |
| Embeddings | `OpenAIDocumentEmbedder` | Создание document embeddings через ProxyAPI |
| Query embedding | `OpenAITextEmbedder` | Создание query embedding через ProxyAPI |
| Суммаризатор | `DocumentSummarizer` | One-sentence summary через OpenAIChatGenerator |
| Хранилище | `UserDocumentsStore` | Upsert и retrieval в/из Pinecone |
| Ingestion | `IngestionPipeline` | Конвертация → embedding → upsert → summary |
| RAG | `DocumentsRAGPipeline` | Query embedding → retrieval → LLM answer |
| Бот | `VPg07TelegramBot` | Telegram-интерфейс, handlers, polling |

## 3. Две независимые зоны Pinecone

| Зона | Namespace | Назначение |
|------|-----------|-----------|
| Память VPg06 | `PINECONE_MEMORY_NAMESPACE` | Персональная память (chat history, tools) |
| Документы VPg07 | `PINECONE_DOCUMENTS_NAMESPACE` | Загруженные документы пользователей |

**Ключевое правило:** VPg07 работает только с documents namespace.
Не смешивает документы пользователей и memory namespace VPg06.

## 4. Цепочки обработки

### File Ingestion

```
Telegram (файл)
    → TelegramFileHandler.validate_filename()
    → bot.download_file() → temp file
    → DoclingDocumentConverter.convert_file() → list[Document]
    → OpenAIDocumentEmbedder.run(documents) → embedded_documents
    → UserDocumentsStore.save_documents(embedded_documents)
    → DocumentSummarizer.summarize(embedded_documents) → summary
    → Telegram: "Готово" + summary
```

### Question Answering (RAG)

```
Telegram (текст)
    → DocumentsRAGPipeline.answer(user_id, question)
    → OpenAITextEmbedder.run(question) → query_embedding
    → UserDocumentsStore.retrieve(user_id, query_embedding, top_k)
    → context из document.content
    → OpenAIChatGenerator.run(messages) → answer
    → Telegram: answer
```

## 5. Правила безопасности

### 5.1 user_id filters

Retrieval всегда ограничивается:
```python
filters={
    "user_id": {"$eq": str(user_id).strip()},
    "source_type": {"$eq": "uploaded_document"},
}
```

### 5.2 Отсутствие локальных embeddings

Все embeddings создаются через ProxyAPI:
- `OpenAIDocumentEmbedder` — для документов
- `OpenAITextEmbedder` — для query

Не используются:
- `SentenceTransformersDocumentEmbedder`
- `SentenceTransformersTextEmbedder`
- `sentence_transformers`
- `transformers`
- `torch`

### 5.3 Отсутствие secret logging

Не логируются:
- API-ключи (ProxyAPI, Pinecone)
- document content
- embedding values
- полный metadata
- telegram_file_id

Логируются только:
- filename
- user_id (числовой)
- тип исключения
- числовые метрики

### 5.4 Очистка temp file

В `finally` блоке `_handle_document` всегда удаляется временный файл:
```python
finally:
    try:
        if temp_path:
            path = Path(temp_path)
            if path.exists():
                path.unlink()
    except Exception:
        pass
```

### 5.5 /clear не удаляет documents namespace

Команда `/clear` в VPg07 **не выполняет очистку**. Она информирует
пользователя, что очистка диалогового контекста доступна в предыдущей
версии бота (VPg06).

Она не удаляет chunks документов из
Pinecone documents namespace.

#### Механизм /clear в VPg06

VPg06 реализует `/clear` через:
- **Handler** (`bot.py`): `@bot.message_handler(commands=["clear"])`
- **Публичный метод** (`hay/assistant.py`):
  `HaystackPersonalAssistant.clear_user_context(user_id)`
- **Удаление**: `self._index.delete(filter=filter_spec, namespace=self.namespace)`
- **Filter**: `{"user_id": {"$eq": user_id}, "type": {"$eq": "user_message"}}`
- **Namespace**: `PINECONE_MEMORY_NAMESPACE` (НЕ documents namespace)

#### Почему VPg07 не вызывает VPg06 /clear

1. Импорт `HaystackPersonalAssistant` потребовал бы создания экземпляра VPg06
2. VPg06 использует собственные настройки (не `get_settings`)
3. Это нарушило бы границу между VPg06 и VPg07
4. `/clear` VPg06 работает с memory namespace, а не documents namespace

**Поэтому VPg07 честно информирует пользователя о наличии /clear в VPg06.**

#### Разделение /clear между версиями

| Версия | /clear удаляет | Namespace |
|--------|---------------|-----------|
| VPg06 | Контекст пользователя (chat history, tools) | `PINECONE_MEMORY_NAMESPACE` |
| VPg07 | Не удаляет ничего. Только информирует. | — |

### 5.6 Разделение ключей

| Ключ | Назначение | Используется в |
|------|-----------|---------------|
| `api_key` (ProxyAPI) | Embedding + Chat | `OpenAIDocumentEmbedder`, `OpenAITextEmbedder`, `DocumentSummarizer`, `OpenAIChatGenerator` |
| `pinecone_api_key` | Pinecone | `UserDocumentsStore` (через `Pinecone` SDK и `PineconeDocumentStore`) |

**Никогда не передаётся ProxyAPI key в Pinecone.**
**Никогда не передаётся Pinecone key в OpenAI-compatible компоненты.**
