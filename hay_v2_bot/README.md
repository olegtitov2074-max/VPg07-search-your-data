# VPg07 — Поиск по своим данным (Telegram-бот)

## 1. Назначение

VPg07 — вторая версия Telegram-бота с RAG-поиском по загруженным пользователем документам.
Бот принимает PDF, DOCX, PPTX, XLSX, HTML, Markdown и TXT-файлы,
создаёт embeddings через ProxyAPI, сохраняет chunks в Pinecone
и отвечает на вопросы по содержимому документов.

## 2. Поддерживаемые форматы

- `.pdf`
- `.docx`
- `.pptx`
- `.xlsx`
- `.html`
- `.htm`
- `.md`
- `.txt`

## 3. Схема запуска

```
pip install -r requirements.txt
python -m hay_v2_bot
```

Или:

```
python hay_v2_bot/main.py
```

## 4. Требуемые env-переменные (имена)

```
PROXYAPI_KEY=
LLM_BASE_URL=
EMBEDDING_MODEL=
CHAT_MODEL=
PINECONE_API_KEY=
PINECONE_INDEX_NAME=
PINECONE_MEMORY_NAMESPACE=
PINECONE_DOCUMENTS_NAMESPACE=
TELEGRAM_BOT_TOKEN=
```

## 5. Установка

```
pip install -r requirements.txt
```

## 6. Запуск

```
python -m hay_v2_bot
```

## 7. Telegram-сценарий

1. Пользователь отправляет файл (PDF, DOCX и т.д.)
2. Бот скачивает файл во временный путь
3. Docling конвертирует файл в chunks
4. ProxyAPI создаёт embeddings
5. Chunks сохраняются в Pinecone (documents namespace)
6. Бот отправляет: «Готово. Я изучил этот файл, теперь можем его обсудить.»
7. Бот отправляет одно предложение summary
8. Пользователь задаёт текстовый вопрос
9. Бот ищет релевантные chunks по user_id filter
10. Бот отвечает на вопрос через LLM (ProxyAPI)

## 8. Правило: embeddings только через ProxyAPI

Все embeddings создаются исключительно через:
- `OpenAIDocumentEmbedder` (для документов)
- `OpenAITextEmbedder` (для query)

с `Secret.from_token(api_key)` и `api_base_url`.

Не используются:
- `SentenceTransformersDocumentEmbedder`
- `SentenceTransformersTextEmbedder`
- `sentence_transformers`
- `LangChain`
- `LlamaIndex`

## 9. Правило: Docling/OCR

Docling использует локальные модели (PyPdfiumDocumentBackend)
для парсинга PDF/DOCX. Это допустимо.

## 10. Ограничение: /clear

Команда `/clear` в VPg07 информирует пользователя, что очистка
диалогового контекста доступна в предыдущей версии бота (VPg06).

Загруженные документы **не удаляются** из Pinecone documents namespace.

### Совместимость с VPg06

| Функция | VPg06 | VPg07 |
|---------|-------|-------|
| Контекстная память (tools, chat) | ✅ | ❌ |
| Загрузка документов (PDF, DOCX...) | ❌ | ✅ |
| RAG-поиск по документам | ❌ | ✅ |
| /clear (очистка памяти) | ✅ | Информация о VPg06 |

- **VPg06** (старый бот): `python bot.py` — контекстная память, tools, /clear
- **VPg07** (новый бот): `python -m hay_v2_bot` — документы, RAG, summary
- Запускайте обе версии раздельно, если нужны обе функции
