# VPg06 — Персональный AI-ассистент

## О проекте

Учебный проект курса AI-консалтинг.

Персональный Telegram-ассистент, созданный на Haystack.
Ассистент использует:
- ProxyAPI как OpenAI-compatible API;
- Pinecone для долговременной векторной памяти;
- cosine similarity для фильтрации смысловых дублей;
- PyTelegramBotAPI для Telegram-интерфейса;
- внешние API-инструменты для фактов, погоды и изображений.

## Возможности

- сохранение только оригинальных сообщений пользователя в Pinecone;
- персональная память с фильтрацией по user_id;
- metadata type=user_message;
- поиск релевантного контекста предыдущих сообщений;
- cosine similarity и защита от смысловых дубликатов;
- Haystack Agent для текстовых запросов;
- CatFactTool: случайный факт о кошках;
- WeatherTool: актуальная погода для указанного города;
- DogImageTool: получение случайной фотографии собаки;
- DogImageAnalyzerTool: анализ картинки через мультимодальную модель;
- отправка изображения собаки в Telegram вместе с AI-caption;
- /start;
- /help;
- /clear;
- безопасное логирование без ключей и токенов.

## Архитектура

```
Telegram user
→ bot.py
→ HaystackPersonalAssistant
→ Context Saver / Context Retriever
→ Pinecone namespace vpg06-personal-assistant
→ ProxyAPI / OpenAI-compatible models

Cat fact request
→ Haystack Agent
→ CatFactTool
→ Cat Facts API

Weather request
→ Haystack Agent
→ WeatherTool
→ Open-Meteo API

Dog image request
→ DogImageTool
→ Dog CEO API
→ DogImageAnalyzerTool
→ ProxyAPI vision analysis
→ Telegram photo + caption
```

Краткое объяснение:
- `bot.py` — пользовательский Telegram-интерфейс;
- `hay/assistant.py` — Haystack-агент, context memory и tools;
- векторная память хранит только user_message;
- результаты tools, ответы бота, URL изображений и caption не записываются в Pinecone;
- `/clear` удаляет только записи текущего Telegram-пользователя;
- используется отдельный namespace VPg06.

## Структура проекта

| Файл | Назначение |
|---|---|
| `bot.py` | Telegram-бот на PyTelegramBotAPI, обработка сообщений и команд |
| `hay/__init__.py` | Пакет Haystack-ассистента |
| `hay/assistant.py` | HaystackPersonalAssistant: Agent, tools, Pinecone memory, dog workflow |
| `requirements.txt` | Зависимости Python-проекта |
| `.env.example` | Шаблон переменных окружения |
| `.gitignore` | Исключает секреты и временные файлы из Git |
| `README.md` | Документация проекта |

## Установка

```powershell
git clone https://github.com/olegtitov2074-max/VPg06-personal-assistant.git
cd VPg06-personal-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Настройка окружения

Создайте локальный файл `.env` на основе `.env.example`.

Перечислите только названия переменных:
- `PROXYAPI_KEY`
- `LLM_BASE_URL`
- `EMBEDDING_MODEL`
- `CHAT_MODEL`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `PINECONE_MEMORY_NAMESPACE`
- `TELEGRAM_BOT_TOKEN`

Объясни:
- `PROXYAPI_KEY` и `LLM_BASE_URL` используются для OpenAI-compatible ProxyAPI;
- `EMBEDDING_MODEL` используется для embeddings;
- `CHAT_MODEL` используется для текстовых ответов и анализа изображения;
- `PINECONE_MEMORY_NAMESPACE` по умолчанию равен `vpg06-personal-assistant`;
- `.env` не должен попадать в Git.

## Запуск

```powershell
python bot.py
```

Бот останавливается комбинацией Ctrl+C.

## Команды и примеры

| Команда или запрос | Результат |
|---|---|
| `/start` | Приветствие и описание возможностей |
| `/help` | Примеры запросов |
| `/clear` | Запрос на очистку памяти текущего пользователя |
| `Расскажи случайный факт о кошках` | Вызов CatFactTool |
| `Какая погода в Москве?` | Вызов WeatherTool |
| `Покажи случайную собаку и расскажи о породе` | Фото собаки и AI-caption |
| `Я изучаю AI-консалтинг` | Сохранение пользовательского контекста |
| `О чём я говорил ранее?` | Ответ с учётом памяти Pinecone |

## Проверка работы

1. Проверка dimension embedding и Pinecone index:
- index metric = cosine;
- dimension = 1536.

2. Проверка semantic memory:
- «Я изучаю AI-консалтинг» → inserted;
- «Я обучаюсь AI-консалтингу» → skipped;
- similarity score около 0.92.

3. Проверка Pinecone retrieval:
- результат фильтруется по user_id;
- используются только документы type=user_message.

4. Проверка CatFactTool:
- Agent вызывает внешний API;
- в логах CatFactTool invoked / completed.

5. Проверка WeatherTool:
- Agent вызывает геокодирование и Weather API;
- в логах WeatherTool invoked / completed.

6. Проверка Dog Image workflow:
- DogImageTool получает URL;
- DogImageAnalyzerTool анализирует изображение;
- has_image_url=True;
- has_image_caption=True.

## Безопасность и ограничения

- `.env` игнорируется Git;
- ключи и токены не выводятся в логах;
- Pinecone retrieval фильтруется по user_id;
- `/clear` удаляет только записи текущего пользователя;
- bot_response и tool outputs не сохраняются в памяти;
- cosine similarity определяет близость темы, но может не различать смысловые противоположности, например:
«Я хочу полететь на Марс» и «Я не хочу полететь на Марс».

## Технологии

- Python
- Haystack
- Pinecone
- `pinecone-haystack`
- OpenAI Python SDK
- ProxyAPI
- PyTelegramBotAPI
- Loguru
- requests
- Cat Facts API
- Open-Meteo
- Dog CEO API

## Статус

Учебный проект курса AI-консалтинг.
Реализованы Haystack-персональный ассистент, векторная память Pinecone, внешние tools и Telegram-интерфейс.
