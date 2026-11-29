#!/usr/bin/env python3
"""Telegram Business-бот: отвечает вместо вас в чатах через любой OpenAI-совместимый ИИ.

Умеет отправлять файлы .txt и .html и изображения (генерация через OpenAI-совместимый API).
Настройка: см. .env.example. Ключ, URL, модели и промпт меняются командами в личке бота
(/setkey, /seturl, /setmodel, /setimagemodel, /setprompt) и сохраняются в settings.json.
"""

import asyncio
import base64
import json
import logging
import os
import random
import re
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
SETTINGS_FILE = BASE_DIR / "settings.json"

log = logging.getLogger("bot")

DEFAULT_PROMPT = (
    "Ты отвечаешь в переписке от имени владельца этого аккаунта. "
    "Пиши коротко, дружелюбно и по-человечески, на языке собеседника. "
    "Не раскрывай, что ты ИИ, если тебя прямо не спросят. "
    "Если нужного ответа нет — скажи, что владелец ответит позже."
)

# Инструкция модели, как отправлять файлы. Бот находит такие блоки в ответе и отправляет файлы.
FILE_INSTRUCTION = (
    "\n\nЕсли нужно отправить файл (.txt или .html), оформи его блоком:\n"
    '<file name="имя.txt">содержимое файла</file>\n'
    "Других расширений не используй. Вне блоков пиши короткий сопроводительный текст.\n"
    "Чтобы отправить картинку, напиши <image>подробное описание картинки</image>."
)
IMAGE_RE = re.compile(r"<image>(.*?)</image>", re.S | re.I)
AI_CMD_RE = re.compile(r"^\.ai\s+(.*)$", re.S | re.I)  # вы пишете «.ai запрос» в чате с другом
AI_QUERY_SYSTEM = (
    "Ответь на запрос владельца коротко и по делу, на языке запроса. "
    "Твой ответ будет отправлен собеседнику в этом чате, поэтому без служебных комментариев."
)
IMAGE_CMD_RE = re.compile(r"^(?:сделай (?:мне )?(?:изображение|картинку)|/image\b)\s*[:,\-]?\s*(.*)$", re.S | re.I)
FILE_RE = re.compile(r'<file name="([^"\s/\\]+\.(?:txt|html))">\n?(.*?)\n?</file>', re.S | re.I)


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    # utf-8-sig убирает BOM, который Блокнот Windows иногда добавляет в начало файла
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.split(" #")[0].strip().strip('"').strip("'"))


load_env_file(ENV_FILE)

# Эти параметры можно менять командами и они сохраняются в settings.json
SAVABLE = ("api_key", "base_url", "model", "image_model", "system_prompt", "enabled", "pause_minutes")

cfg = {
    "bot_token": os.getenv("BOT_TOKEN", ""),
    "owner_id": int(os.getenv("OWNER_ID", "0") or 0),
    "api_key": os.getenv("AI_API_KEY", ""),
    "base_url": os.getenv("AI_BASE_URL", "https://api.openai.com/v1"),
    "model": os.getenv("AI_MODEL", "gpt-4o-mini"),
    "image_model": os.getenv("IMAGE_MODEL", ""),
    "system_prompt": DEFAULT_PROMPT,
    "pause_minutes": int(os.getenv("MANUAL_PAUSE_MINUTES", "30") or 30),
    "enabled": True,
}

tg_http: httpx.AsyncClient = None  # клиент для Telegram (создаётся в main())
ai_http: httpx.AsyncClient = None  # клиент для ИИ
history = defaultdict(lambda: deque(maxlen=30))  # chat_id -> последние сообщения
paused_until: dict[int, float] = {}  # chat_id -> время, до которого бот молчит (вы ответили вручную)
last_incoming: dict[int, int] = {}  # chat_id -> message_id последнего входящего сообщения


def load_settings() -> None:
    if SETTINGS_FILE.exists():
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in data.items() if k in SAVABLE})


def save_setting(key: str, value) -> None:
    cfg[key] = value
    data = {k: cfg[k] for k in SAVABLE}
    SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- Telegram ----------

def _tg_result(r: httpx.Response, method: str):
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram {method}: {data.get('description')}")
    return data["result"]


async def tg(method: str, **params):
    r = await tg_http.post(f"https://api.telegram.org/bot{cfg['bot_token']}/{method}", json=params)
    return _tg_result(r, method)


async def tg_upload(method: str, data: dict, files: dict):
    r = await tg_http.post(
        f"https://api.telegram.org/bot{cfg['bot_token']}/{method}", data=data, files=files, timeout=300
    )
    return _tg_result(r, method)


async def send_text(chat_id: int, text: str, conn_id: str | None = None) -> None:
    params = {"chat_id": chat_id, "text": text[:4096]}
    if conn_id:
        params["business_connection_id"] = conn_id
    await tg("sendMessage", **params)


async def send_file(chat_id: int, name: str, content: str, conn_id: str | None = None) -> None:
    data = {"chat_id": str(chat_id)}
    if conn_id:
        data["business_connection_id"] = conn_id
    mime = "text/html" if name.lower().endswith(".html") else "text/plain"
    await tg_upload("sendDocument", data, {"document": (name, content.encode("utf-8"), mime)})


async def notify_owner(text: str) -> None:
    if cfg["owner_id"]:
        try:
            await send_text(cfg["owner_id"], text)
        except Exception:
            log.exception("Не удалось написать владельцу")


# ---------- ИИ ----------

async def ask_llm(messages: list[dict], system: str | None = None) -> str:
    if not cfg["api_key"]:
        raise RuntimeError("не задан API-ключ, используйте /setkey")
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": (system or cfg["system_prompt"]) + FILE_INSTRUCTION}, *messages],
    }
    r = await ai_http.post(
        cfg["base_url"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {cfg['api_key']}"},
        json=payload,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"].strip()


def split_files(answer: str) -> tuple[str, list[tuple[str, str]]]:
    files = [(m.group(1), m.group(2)) for m in FILE_RE.finditer(answer)]
    return FILE_RE.sub("", answer).strip(), files


async def generate_image(prompt: str) -> bytes:
    """OpenAI-совместимый API: POST /images/generations."""
    if not cfg["image_model"]:
        raise RuntimeError("не задана модель изображений, используйте /setimagemodel")
    if not cfg["api_key"]:
        raise RuntimeError("не задан API-ключ, используйте /setkey")
    r = await ai_http.post(
        cfg["base_url"].rstrip("/") + "/images/generations",
        headers={"Authorization": f"Bearer {cfg['api_key']}"},
        json={"model": cfg["image_model"], "prompt": prompt},
        timeout=300,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    item = r.json()["data"][0]
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        img = await ai_http.get(item["url"], follow_redirects=True)
        img.raise_for_status()
        return img.content
    raise RuntimeError("провайдер не вернул изображение")


async def send_photo(chat_id: int, data: bytes, conn_id: str | None = None, caption: str = "") -> None:
    form = {"chat_id": str(chat_id)}
    if conn_id:
        form["business_connection_id"] = conn_id
    if caption:
        form["caption"] = caption[:1024]
    name, mime = ("image.jpg", "image/jpeg") if data[:2] == b"\xff\xd8" else ("image.png", "image/png")
    await tg_upload("sendPhoto", form, {"photo": (name, data, mime)})


async def make_image_for_owner(chat_id: int, prompt: str) -> None:
    await reply_private(chat_id, "Рисую изображение, подождите...")
    try:
        await send_photo(chat_id, await generate_image(prompt), caption=prompt)
    except Exception as e:
        log.exception("Ошибка генерации изображения")
        await reply_private(chat_id, f"Не удалось сделать изображение: {e}")


# ---------- Личка с ботом (только владелец управляет) ----------

HELP = (
    "Команды (только для владельца):\n"
    "/status — текущие настройки\n"
    "/setkey КЛЮЧ — API-ключ\n"
    "/seturl URL — базовый URL API (например https://api.openai.com/v1)\n"
    "/setmodel МОДЕЛЬ — модель для текста, например gpt-4o-mini\n"
    "/setimagemodel МОДЕЛЬ — модель для изображений\n"
    "/setprompt ТЕКСТ — инструкция, как отвечать от вашего имени\n"
    "/pause МИНУТЫ — молчать в чате N минут после вашего ручного ответа\n"
    "/on и /off — включить/выключить автоответы\n"
    "/test — проверить связь с ИИ\n\n"
    "Картинка: напишите «сделай изображение <описание>» или /image <описание>."
)


async def reply_private(chat_id: int, text: str) -> None:
    await send_text(chat_id, text)


async def handle_private(msg: dict) -> None:
    chat_id = msg["chat"]["id"]
    sender_id = msg.get("from", {}).get("id")
    text = (msg.get("text") or "").strip()
    if not text:
        return

    if not cfg["owner_id"]:
        # Узнать свой ID: первый /start выводит его
        await reply_private(chat_id, f"Ваш Telegram ID: {sender_id}\nДобавьте его в .env как OWNER_ID и перезапустите бота.")
        return
    if sender_id != cfg["owner_id"]:
        return  # посторонним не отвечаем

    img = IMAGE_CMD_RE.match(text)
    if img:
        prompt = img.group(1).strip()
        if prompt:
            await make_image_for_owner(chat_id, prompt)
        else:
            await reply_private(chat_id, "Напишите описание, например: сделай изображение кот в космосе")
        return

    cmd, _, arg = text.partition(" ")
    cmd = cmd.split("@")[0].lower()
    arg = arg.strip()

    # Удаляем сообщение с ключом из чата, чтобы он не висел в истории
    if cmd == "/setkey":
        try:
            await tg("deleteMessage", chat_id=chat_id, message_id=msg["message_id"])
        except Exception:
            pass

    if cmd in ("/start", "/help"):
        await reply_private(chat_id, "Бот готов.\n\n" + HELP)
    elif cmd == "/status":
        key = cfg["api_key"]
        masked = (key[:4] + "..." + key[-4:]) if len(key) > 10 else ("задан" if key else "не задан")
        await reply_private(
            chat_id,
            f"Автоответы: {'вкл' if cfg['enabled'] else 'выкл'}\n"
            f"URL: {cfg['base_url']}\n"
            f"Модель текста: {cfg['model']}\n"
            f"Модель изображений: {cfg['image_model'] or 'не задана'}\n"
            f"Ключ: {masked}\n"
            f"Пауза после ручного ответа: {cfg['pause_minutes']} мин\n"
            f"Промпт: {cfg['system_prompt']}",
        )
    elif cmd == "/setkey" and arg:
        save_setting("api_key", arg)
        await reply_private(chat_id, "Ключ сохранён.")
    elif cmd == "/seturl" and arg:
        save_setting("base_url", arg)
        await reply_private(chat_id, f"URL сохранён: {arg}")
    elif cmd == "/setmodel" and arg:
        save_setting("model", arg)
        await reply_private(chat_id, f"Модель текста: {arg}")
    elif cmd == "/setimagemodel" and arg:
        save_setting("image_model", arg)
        await reply_private(chat_id, f"Модель изображений: {arg}")
    elif cmd == "/setprompt" and arg:
        save_setting("system_prompt", arg)
        await reply_private(chat_id, "Промпт сохранён.")
    elif cmd == "/pause" and arg.isdigit():
        save_setting("pause_minutes", int(arg))
        await reply_private(chat_id, f"Пауза после ручного ответа: {arg} мин.")
    elif cmd == "/on":
        save_setting("enabled", True)
        await reply_private(chat_id, "Автоответы включены.")
    elif cmd == "/off":
        save_setting("enabled", False)
        await reply_private(chat_id, "Автоответы выключены.")
    elif cmd == "/test":
        try:
            answer = await ask_llm([{"role": "user", "content": "Привет! Ответь одним коротким предложением."}])
            await reply_private(chat_id, f"ИИ отвечает:\n{answer}")
        except Exception as e:
            await reply_private(chat_id, f"Ошибка: {e}")
    else:
        await reply_private(chat_id, HELP)


async def deliver(chat_id: int, conn_id: str | None, answer: str) -> None:
    """Отправляет ответ ИИ в чат: текст, файлы и картинки из специальных блоков."""
    images = [m.group(1).strip() for m in IMAGE_RE.finditer(answer)]
    reply_text, files = split_files(IMAGE_RE.sub("", answer))
    if reply_text:
        await send_text(chat_id, reply_text, conn_id)
    for name, content in files:
        try:
            await send_file(chat_id, name, content, conn_id)
        except Exception as e:
            log.exception("Не удалось отправить файл %s", name)
            await notify_owner(f"⚠️ Не смог отправить файл {name}: {e}")
    for prompt in images:
        try:
            await send_photo(chat_id, await generate_image(prompt), conn_id)
        except Exception as e:
            log.exception("Не удалось сделать изображение")
            await notify_owner(f"⚠️ Не смог сделать изображение «{prompt[:50]}»: {e}")
    log.info("Ответил в чате %s (файлов: %d, картинок: %d)", chat_id, len(files), len(images))


async def ai_query_from_owner(msg: dict, query: str) -> None:
    """Вы пишете «.ai запрос» в чате с собеседником: бот отвечает ИИ прямо в этом чате."""
    if not query:
        return
    conn_id = msg.get("business_connection_id")
    chat_id = msg["chat"]["id"]
    context = list(history[chat_id])[-10:]
    try:
        answer = await ask_llm([*context, {"role": "user", "content": query}], system=AI_QUERY_SYSTEM)
    except Exception as e:
        log.exception("Ошибка ИИ по запросу владельца")
        await notify_owner(f"⚠️ Не смог ответить по запросу «{query[:50]}»: {e}")
        return
    history[chat_id].append({"role": "assistant", "content": answer})
    await deliver(chat_id, conn_id, answer)


# ---------- Business-чаты (сообщения от клиентов) ----------

async def handle_business(msg: dict) -> None:
    conn_id = msg.get("business_connection_id")
    chat_id = msg["chat"]["id"]
    sender = msg.get("from") or {}
    text = msg.get("text")
    if not text:
        return  # фото/стикеры и т.п. пропускаем

    # Вы сами написали в этом чате — бот замолкает на заданное время
    if cfg["owner_id"] and sender.get("id") == cfg["owner_id"]:
        ai_cmd = AI_CMD_RE.match(text)
        if ai_cmd:
            await ai_query_from_owner(msg, ai_cmd.group(1).strip())
            return
        history[chat_id].append({"role": "assistant", "content": text})
        paused_until[chat_id] = time.time() + cfg["pause_minutes"] * 60
        return

    if sender.get("is_bot"):
        return

    history[chat_id].append({"role": "user", "content": text})
    if not cfg["enabled"] or paused_until.get(chat_id, 0) > time.time():
        return

    my_id = msg["message_id"]
    last_incoming[chat_id] = my_id
    await asyncio.sleep(random.uniform(2, 4))  # имитация живого человека
    if last_incoming.get(chat_id) != my_id:
        return  # за это время пришло новое сообщение — ответит оно

    try:
        answer = await ask_llm(list(history[chat_id]))
    except Exception as e:
        log.exception("Ошибка ИИ")
        await notify_owner(f"⚠️ Не смог ответить в чате {sender.get('first_name', chat_id)}: {e}")
        return

    history[chat_id].append({"role": "assistant", "content": answer})
    await deliver(chat_id, conn_id, answer)


async def process(update: dict) -> None:
    try:
        if "business_message" in update:
            await handle_business(update["business_message"])
        elif "message" in update and update["message"]["chat"]["type"] == "private":
            await handle_private(update["message"])
        elif "business_connection" in update:
            bc = update["business_connection"]
            log.info("Business-подключение %s", "включено" if bc.get("is_enabled") else "отключено")
    except Exception:
        log.exception("Ошибка обработки обновления")


async def main() -> None:
    global tg_http, ai_http
    load_settings()
    if not cfg["bot_token"] or ":" not in cfg["bot_token"]:
        raise SystemExit(
            f"BOT_TOKEN не найден или пуст. Файл искали здесь: {ENV_FILE}\n"
            "Проверьте: 1) файл называется именно .env (а не .env.example или .env.txt), "
            "2) строка вида BOT_TOKEN=токен без кавычек и пробелов вокруг знака =, "
            "3) файл сохранён после вставки токена."
        )

    # TG_PROXY, например http://127.0.0.1:10809 или socks5://127.0.0.1:1080 (нужен httpx[socks] для socks)
    tg_http = httpx.AsyncClient(timeout=httpx.Timeout(70, connect=30), proxy=os.getenv("TG_PROXY") or None)
    ai_http = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=30))

    while True:
        try:
            me = await tg("getMe")
            break
        except RuntimeError as e:
            # Telegram ответил, но отказал (например, неверный токен) - повтор не поможет
            raise SystemExit(f"Telegram отклонил запрос: {e}. Проверьте BOT_TOKEN в .env (токен от @BotFather).")
        except Exception as e:
            log.error(
                "Нет связи с api.telegram.org (%s). Проверьте интернет или задайте TG_PROXY в .env. Повтор через 10 сек.",
                type(e).__name__,
            )
            await asyncio.sleep(10)

    log.info("Бот @%s запущен. Владелец: %s", me.get("username"), cfg["owner_id"] or "не задан")

    offset = None
    tasks = set()
    while True:
        try:
            updates = await tg(
                "getUpdates",
                offset=offset,
                timeout=50,
                allowed_updates=["message", "business_connection", "business_message"],
            )
        except Exception as e:
            log.warning("getUpdates: %s", e)
            await asyncio.sleep(5)
            continue
        for upd in updates:
            offset = upd["update_id"] + 1
            task = asyncio.create_task(process(upd))
            tasks.add(task)
            task.add_done_callback(tasks.discard)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
