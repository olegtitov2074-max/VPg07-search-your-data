"""Telegram-бот с контекстной памятью на основе Haystack Personal Assistant."""

import logging
import os

from dotenv import load_dotenv
import telebot

from hay.assistant import HaystackPersonalAssistant

# ---------------------------------------------------------------------------
# Логирование (без секретов)
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

load_dotenv()

bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
if not bot_token:
    raise ValueError(
        "Отсутствует обязательная переменная окружения: TELEGRAM_BOT_TOKEN"
    )

bot = telebot.TeleBot(bot_token)
assistant = HaystackPersonalAssistant()


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------


@bot.message_handler(commands=["start"])
def send_welcome(message):
    """Команда /start: краткое объяснение возможностей бота."""
    bot.reply_to(
        message,
        "Привет! Я персональный AI-ассистент с долговременной памятью.\n"
        "Я могу:\n"
        "• учитывать контекст наших предыдущих сообщений;\n"
        "• рассказать случайный факт о кошках;\n"
        "• сообщить актуальную погоду;\n"
        "• показать случайную собаку и кратко описать её.\n"
        "\n"
        "Команды:\n"
        "/help — помощь\n"
        "/clear — очистить мою сохранённую память",
    )


@bot.message_handler(commands=["help"])
def send_help(message):
    """Команда /help: примеры запросов."""
    bot.reply_to(
        message,
        "Примеры запросов:\n"
        "• Расскажи случайный факт о кошках.\n"
        "• Какая погода в Москве?\n"
        "• Покажи случайную собаку и расскажи, какая это может быть порода.\n"
        "• Я изучаю AI-консалтинг.\n"
        "• О чём я говорил ранее?\n"
        "• /clear",
    )


@bot.message_handler(commands=["clear"])
def handle_clear(message):
    """Команда /clear: очистка памяти текущего пользователя."""
    try:
        user_id = message.from_user.id
        result = assistant.clear_user_context(user_id)
        logger.info(
            "Telegram clear requested | user_id={}",
            user_id,
        )
        bot.reply_to(
            message,
            "Запрос на очистку вашей сохранённой памяти отправлен.",
        )
    except Exception as e:
        error_type = type(e).__name__
        logger.info(
            "Telegram clear failed | user_id={} | error_type={}",
            message.from_user.id,
            error_type,
        )
        bot.reply_to(
            message,
            "Не удалось обработать запрос. Попробуйте ещё раз позже.",
        )


# ---------------------------------------------------------------------------
# Обычные текстовые сообщения
# ---------------------------------------------------------------------------


def _split_text(text: str, limit: int) -> list[str]:
    """Разбивает текст на сообщения длиной не более limit символов.

    Делает попытку разделить по переносу строки, затем по последнему пробелу.
    Если ни одно не подходит — режет строго по лимиту.
    """
    parts: list[str] = []
    while len(text) > limit:
        # 1. Перенос строки
        last_newline = text.rfind("\n", 0, limit)
        if last_newline != -1:
            parts.append(text[:last_newline])
            text = text[last_newline + 1:]
            continue

        # 2. Последний пробел
        last_space = text.rfind(" ", 0, limit)
        if last_space != -1:
            parts.append(text[:last_space].rstrip())
            text = text[last_space + 1:]
            continue

        # 3. Жёсткий разрез по лимиту
        parts.append(text[:limit])
        text = text[limit:]

    if text:
        parts.append(text)
    return parts


@bot.message_handler(
    content_types=["text"],
    func=lambda m: bool(m.text and not m.text.strip().startswith("/")),
)
def handle_message(message):
    """Обработчик обычных текстовых сообщений."""
    try:
        user = message.from_user
        user_id = user.id
        telegram_user = {
            "username": user.username or "",
            "first_name": user.first_name or "",
            "last_name": user.last_name or "",
        }

        user_message = (message.text or "").strip()
        if not user_message:
            return

        logger.info(
            "Telegram message received | user_id={}",
            user_id,
        )

        result = assistant.run(
            user_id=user_id,
            user_message=user_message,
            telegram_user=telegram_user,
        )

        image_url = result.get("image_url")
        if image_url:
            caption = result.get("image_caption") or "Вот случайная фотография собаки."
            if len(caption) > 900:
                caption = caption[:900]
            bot.send_photo(
                chat_id=message.chat.id,
                photo=image_url,
                caption=caption,
            )
            logger.info(
                "Telegram response sent | user_id={} | type=photo",
                user_id,
            )
        else:
            answer = result.get("answer") or "Не удалось сформировать ответ."
            parts = _split_text(answer, 4000)
            for part in parts:
                bot.send_message(
                    chat_id=message.chat.id,
                    text=part,
                )
            logger.info(
                "Telegram response sent | user_id={} | type=text",
                user_id,
            )

    except Exception as e:
        error_type = type(e).__name__
        logger.info(
            "Telegram handler failed | user_id={} | error_type={}",
            message.from_user.id,
            error_type,
        )
        bot.reply_to(
            message,
            "Не удалось обработать запрос. Попробуйте ещё раз позже.",
        )


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        bot.infinity_polling(skip_pending=True)
    except KeyboardInterrupt:
        logger.info("Telegram bot stopped")
