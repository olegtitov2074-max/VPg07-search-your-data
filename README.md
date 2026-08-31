# VPg07 — Search Your Data Telegram Bot

Telegram RAG-бот для поиска и ответов на вопросы по документам пользователя.
Пользователь загружает файл (PDF, DOCX и др.), бот извлекает текст, создаёт
embeddings, сохраняет фрагменты в Pinecone и отвечает на вопросы по содержимому
документов с учётом изоляции данных между пользователями.

Учебный проект курса AI-консалтинг.

## Возможности

- загрузка документов прямо в чат Telegram (как Document);
- извлечение текста и разбиение на фрагменты (chunking) через Docling;
- создание embeddings через OpenAI-compatible API (ProxyAPI);
- хранение фрагментов в Pinecone в отдельном namespace;
- автоматическое краткое резюме документа после загрузки;
- ответы на вопросы по загруженным документам (RAG);
- изоляция данных: поиск выполняется только по документам текущего пользователя;
- команды `/start`, `/help`, `/clear`;
- безопасное логирование без ключей, токенов и содержимого документов.

## Поддерживаемые форматы

- PDF (`.pdf`)
- DOCX (`.docx`)
- PPTX (`.pptx`)
- XLSX (`.xlsx`)
- HTML (`.html`, `.htm`)
- Markdown (`.md`)
- TXT (`.txt`)

## Архитектура

Проект состоит из двух частей:

- `hay_v2_bot/` — актуальный бот поиска по документам (VPg07);
- `bot.py`, `hay/` — предыдущая версия с персональной памятью (не является частью функциональности VPg07).

### Последовательность обработки

```
Загрузка документа:
Telegram (document) → скачивание во временный файл → Docling → chunking
→ embeddings (ProxyAPI) → Pinecone upsert → summary → Telegram

Вопрос пользователя:
Telegram (текст) → query embedding (ProxyAPI) → Pinecone retrieval
(фильтр по Telegram user_id) → контекст → LLM-ответ (ProxyAPI) → Telegram
```

### Ключевые параметры

| Параметр | Значение |
|---|---|
| Pinecone namespace документов | `vpg07-user-documents` |
| Размерность embeddings | 1536 |
| Изоляция retrieval | фильтр по Telegram `user_id` + `source_type=uploaded_document` |
| Максимальный размер файла | 20 МБ |
| Количество фрагментов на запрос (top_k) | 5 |

## Структура проекта

```
VPg07-search-your-data/
├── hay_v2_bot/                  # VPg07 — бот поиска по документам
│   ├── main.py                  # Точка входа
│   ├── config.py                # Конфигурация из .env (lazy-loading)
│   ├── bot/
│   │   └── telegram_bot.py      # Telegram-бот: команды, файлы, вопросы
│   ├── components/
│   │   ├── docling_converter.py # Извлечение текста и chunking (Docling)
│   │   ├── document_store.py    # Pinecone: upsert и retrieval документов
│   │   ├── file_handler.py      # Валидация файлов, безопасные temp-пути
│   │   └── summarizer.py        # Краткое резюме документа
│   └── pipelines/
│       ├── ingestion_pipeline.py   # Файл → chunks → embeddings → Pinecone
│       └── generation_pipeline.py  # Вопрос → retrieval → LLM-ответ
├── bot.py                       # Предыдущая версия бота (персональная память)
├── hay/                         # Модули предыдущей версии
├── pinecone_manager.py          # Управление Pinecone
├── requirements.txt             # Зависимости
└── .env.example                 # Шаблон переменных окружения
```

## Технологический стек

- Python
- [Haystack](https://github.com/deepset-ai/haystack) (`haystack-ai`) — pipelines, embeddings, генерация
- `pinecone-haystack` — интеграция Haystack с Pinecone
- [Docling](https://github.com/DS4SD/docling) (`docling-haystack`) — извлечение текста из PDF/DOCX
- Pinecone — векторная база данных
- ProxyAPI — OpenAI-compatible API (embeddings и chat)
- pyTelegramBotAPI — Telegram-интерфейс
- python-dotenv — загрузка конфигурации
- loguru, requests

## Установка и запуск (Windows PowerShell)

```powershell
git clone https://github.com/olegtitov2074-max/VPg07-search-your-data.git
cd VPg07-search-your-data

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Запуск:

```powershell
python -m hay_v2_bot.main
```

Бот останавливается комбинацией Ctrl+C.

## Настройка окружения

Создайте файл `.env` в корне проекта на основе `.env.example` со следующими
переменными (значения указывайте только локально, `.env` не должен попадать в Git):

| Переменная | Назначение |
|---|---|
| `PROXYAPI_KEY` | Ключ ProxyAPI (embeddings и chat) |
| `LLM_BASE_URL` | Base URL OpenAI-compatible endpoint |
| `EMBEDDING_MODEL` | Модель embeddings |
| `CHAT_MODEL` | Модель для генерации ответов и резюме |
| `PINECONE_API_KEY` | Ключ Pinecone |
| `PINECONE_INDEX_NAME` | Имя Pinecone index |
| `PINECONE_MEMORY_NAMESPACE` | Namespace памяти предыдущей версии |
| `PINECONE_DOCUMENTS_NAMESPACE` | Namespace загруженных документов (`vpg07-user-documents`) |
| `TELEGRAM_BOT_TOKEN` | Токен Telegram-бота |

## Инструкция пользователя

1. Отправьте боту команду `/start` — бот расскажет о своих возможностях.
2. Отправьте документ (PDF, DOCX и т.д.) как **Document** (файл, а не фото).
3. Дождитесь сообщений: подтверждение приёма файла, затем статус
   «Готово» и краткое резюме документа.
4. Задайте вопрос по содержимому документа обычным текстом — бот ответит
   на основе найденных фрагментов.
5. `/help` — справка по форматам и сценариям.
6. `/clear` — см. ограничение ниже.

## Privacy и data isolation

- Retrieval всегда ограничен документами конкретного Telegram `user_id`:
  фильтр по `meta.user_id` и `meta.source_type=uploaded_document`.
- Документы разных пользователей не смешиваются: пользователь не получит
  фрагменты из чужих загрузок.
- Содержимое документов, embeddings и ключи не логируются.
- Временные файлы удаляются сразу после обработки.

## Ограничение /clear

В VPg07 команда `/clear` **не удаляет** ранее загруженные документы
из Pinecone. Загруженные фрагменты остаются доступными для поиска.
Очистка диалогового контекста доступна в предыдущей версии бота (`bot.py`).

## Troubleshooting

| Проблема | Решение |
|---|---|
| Бот не запускается | Проверьте `TELEGRAM_BOT_TOKEN` в `.env` |
| Ошибка embeddings или генерации | Проверьте `PROXYAPI_KEY` и `LLM_BASE_URL` |
| Ошибка сохранения или поиска | Проверьте `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` и что index существует |
| «Файл не поддерживается» | Убедитесь, что расширение входит в список поддерживаемых форматов |
| Дублирующиеся фрагменты | Не загружайте один и тот же документ повторно — каждый запуск ingestion создаёт новые chunks в Pinecone |

## Статус тестирования

Проект прошёл ручное end-to-end тестирование:

- ✅ `/start` — приветствие отправляется;
- ✅ `/help` — справка отправляется;
- ✅ `/clear` — ответ отправляется (документы не удаляются);
- ✅ загрузка PDF — скачивание, Docling-извлечение и chunking;
- ✅ embeddings через ProxyAPI;
- ✅ Pinecone upsert фрагментов;
- ✅ summary документа;
- ✅ Pinecone retrieval с изоляцией по user_id;
- ✅ RAG-ответ на вопрос по ранее загруженному документу.
