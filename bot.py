import asyncio
import hashlib
import hmac
import logging
import os
import sys
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import uvicorn
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ai_engine import AirbnbAIEngine, FALLBACK_REPLY, MODEL_PROFILES
from pms import (
    DemoInboxStore,
    HospitableMessenger,
    IncomingAirbnbMessage,
    demo_conversation_id,
    parse_hospitable_webhook,
)

# Windows 콘솔에서 한글 및 실시간 로그가 깨지거나 지연되지 않도록 설정
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
LISTING_INFO_PATH = BASE_DIR / "listing_info.md"  # 실제 숙소 정보 (비공개, Git 제외)
LISTING_DEMO_PATH = BASE_DIR / "listing_demo.md"  # 가상 숙소 정보 (공개 데모/텔레그램 테스트용)
DEMO_HTML_PATH = BASE_DIR / "demo.html"

load_dotenv(BASE_DIR / ".env")
# 로컬 테스트용 스위치: true로 설정하면 데모 화면/텔레그램에서도 실제 숙소 정보를 사용합니다. (공개 배포 시 절대 켜지 마세요)
USE_REAL_LISTING_FOR_DEMO = (os.getenv("USE_REAL_LISTING_FOR_DEMO") or "").strip().lower() in ("1", "true", "yes")


def listing_for_source(source: str) -> Path:
    """실제 에어비앤비(Hospitable) 메시지만 실제 숙소 정보를 쓰고, 공개 접점은 가상 정보를 씁니다."""
    if source == "hospitable" or USE_REAL_LISTING_FOR_DEMO:
        return LISTING_INFO_PATH
    return LISTING_DEMO_PATH


TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
HOST_CHAT_ID = (os.getenv("HOST_CHAT_ID") or "").strip() or None
HOSPITABLE_API_TOKEN = (os.getenv("HOSPITABLE_API_TOKEN") or "").strip() or None
WEBHOOK_BASE_URL = (
    os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or ""
).strip().rstrip("/")
HOSPITABLE_WEBHOOK_SECRET = (os.getenv("HOSPITABLE_WEBHOOK_SECRET") or "").strip() or None
PORT = int(os.getenv("PORT", "8000"))

TELEGRAM_WEBHOOK_SECRET = (
    os.getenv("TELEGRAM_WEBHOOK_SECRET")
    or hashlib.sha256(f"tg-webhook:{TELEGRAM_TOKEN}".encode()).hexdigest()[:32]
)

ai_engine = AirbnbAIEngine(api_key=GEMINI_API_KEY, listing_info_path=LISTING_DEMO_PATH)
demo_store = DemoInboxStore()
pms_messenger = HospitableMessenger(api_token=HOSPITABLE_API_TOKEN, demo_store=demo_store)


@dataclass
class PendingInquiry:
    inquiry_id: int
    incoming: IncomingAirbnbMessage
    guest_language: str
    reason: str
    alert_message_id: int | None = None
    resolved: bool = False


# 재시작 후 이전 알림의 문의 번호가 새 문의와 겹치지 않도록 현재 시각에서 시작합니다.
_inquiry_seq = int(time.time()) % 100_000
MAX_SEEN_MESSAGES = 1000
_seen_messages: OrderedDict[tuple[str, str], None] = OrderedDict()
_inquiries: dict[int, PendingInquiry] = {}
_alert_msg_to_inquiry: dict[int, int] = {}
_active_reply_target: dict[str, int] = {}  # chat_id(str) -> inquiry_id

ptb_app: Application | None = None


def _next_inquiry_id() -> int:
    global _inquiry_seq
    _inquiry_seq += 1
    return _inquiry_seq


def is_duplicate_message(incoming: IncomingAirbnbMessage) -> bool:
    """같은 웹훅이 다시 오면 True. 메시지 ID가 없으면 중복 여부를 판단하지 않습니다."""
    if not incoming.message_id:
        return False
    key = (incoming.conversation_id, incoming.message_id)
    if key in _seen_messages:
        return True
    _seen_messages[key] = None
    while len(_seen_messages) > MAX_SEEN_MESSAGES:
        _seen_messages.popitem(last=False)
    return False


async def send_host_alert_for_airbnb(
    incoming: IncomingAirbnbMessage,
    reason: str,
    guest_language: str,
    *,
    is_error: bool = False,
) -> PendingInquiry | None:
    inquiry_id = _next_inquiry_id()
    inquiry = PendingInquiry(
        inquiry_id=inquiry_id,
        incoming=incoming,
        guest_language=guest_language,
        reason=reason,
    )
    _inquiries[inquiry_id] = inquiry

    if not HOST_CHAT_ID or not ptb_app:
        logger.warning("HOST_CHAT_ID 또는 텔레그램 봇이 준비되지 않아 호스트 알림을 건너뜁니다.")
        return inquiry

    title = (
        f"[에어비앤비 AI 오류 - 직접 확인 필요] #{inquiry_id}"
        if is_error
        else f"[에어비앤비 호스트 확인 필요] #{inquiry_id}"
    )
    lang_note = (
        f"게스트 언어({guest_language})로 자동 번역되어 전송됩니다."
        if not guest_language.lower().startswith("ko")
        else "에어비앤비 채팅창에 바로 전송됩니다."
    )
    alert_text = (
        f"{title}\n"
        f"- 출처: {'데모 시뮬레이터' if incoming.source == 'demo' else 'Hospitable (에어비앤비)'}\n"
        f"- 게스트: {incoming.guest_name} (예약 {incoming.reservation_id})\n"
        f"- 질문: {incoming.body}\n"
        f"- 사유: {reason}\n\n"
        f"💬 아래 [답장하기] 버튼을 누르거나 이 메시지에 바로 '답장(Reply)'으로 답변을 보내시면 {lang_note}"
    )
    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✏️ 이 질문에 답장하기", callback_data=f"reply:{inquiry_id}"),
                InlineKeyboardButton("✅ 확인 완료", callback_data=f"close:{inquiry_id}"),
            ]
        ]
    )

    try:
        sent = await ptb_app.bot.send_message(
            chat_id=HOST_CHAT_ID,
            text=alert_text,
            reply_markup=keyboard,
        )
        inquiry.alert_message_id = sent.message_id
        _alert_msg_to_inquiry[sent.message_id] = inquiry_id
        logger.info("호스트 텔레그램 알림 전송 완료 (#%d)", inquiry_id)
        if incoming.source == "demo":
            demo_store.add_event(incoming.conversation_id, f"호스트 텔레그램 알림 발송 완료 (문의 #{inquiry_id})")
    except Exception as exc:
        logger.error("호스트 텔레그램 알림 전송 실패: %s", exc)
        if incoming.source == "demo":
            demo_store.add_event(incoming.conversation_id, f"호스트 텔레그램 알림 실패: {exc}")

    return inquiry


async def process_airbnb_message(incoming: IncomingAirbnbMessage) -> dict:
    """Hospitable 웹훅(실제 또는 데모)으로 들어온 에어비앤비 게스트 메시지를 처리합니다."""
    logger.info(
        "에어비앤비 질문 수신 [%s/%s] (%s): %s",
        incoming.source,
        incoming.reservation_id,
        incoming.guest_name,
        incoming.body,
    )
    if incoming.source == "demo":
        demo_store.add_message(incoming.conversation_id, "guest", incoming.body, meta=incoming.guest_name)
        demo_store.add_event(
            incoming.conversation_id,
            f"Hospitable 웹훅 수신: {incoming.guest_name} → \"{incoming.body}\""
        )

    try:
        decision, used_model, elapsed = await ai_engine.analyze_guest_message(
            incoming.body,
            listing_path=listing_for_source(incoming.source),
            checkin_date=incoming.checkin_date,
        )
    except Exception as exc:
        logger.error("에어비앤비 메시지 AI 처리 실패: %s", exc)
        sent_ok = await pms_messenger.send_reply(
            incoming,
            FALLBACK_REPLY,
            role="ai",
            meta="오류 자동 안내",
        )
        reason = f"AI 응답 오류 ({type(exc).__name__})"
        if not sent_ok:
            reason += " / 기본 안내도 전송 실패 - 에어비앤비에서 직접 확인 필요"
        if incoming.source == "demo":
            demo_store.add_event(incoming.conversation_id, f"AI 응답 실패({type(exc).__name__}) → 기본 안내 발송 및 호스트 알림")
        await send_host_alert_for_airbnb(
            incoming,
            reason=reason,
            guest_language="ko",
            is_error=True,
        )
        return {"ok": True, "needs_host": True, "error": str(exc)}

    logger.info(
        "에어비앤비 AI 판단 (모델=%s, %.2f초): needs_host=%s / lang=%s / 사유=%s",
        used_model,
        elapsed,
        decision.needs_host,
        decision.guest_language,
        decision.reason,
    )

    if incoming.source == "demo":
        demo_store.add_event(
            incoming.conversation_id,
            f"Gemini 판단 완료 ({used_model}, {elapsed:.2f}초): needs_host={decision.needs_host} / {decision.reason}"
        )

    sent_ok = await pms_messenger.send_reply(
        incoming,
        decision.reply_text,
        role="ai",
        meta=f"{used_model} · {elapsed:.1f}초",
    )

    if decision.needs_host or not sent_ok:
        reason = decision.reason
        if not sent_ok:
            reason += " / AI 답변 전송 실패 - 에어비앤비에서 직접 확인 필요"
        await send_host_alert_for_airbnb(
            incoming,
            reason=reason,
            guest_language=decision.guest_language,
        )
    elif incoming.source == "demo":
        demo_store.add_event(incoming.conversation_id, "에어비앤비 채팅창에 AI 즉시 답변 전송 완료")

    return {
        "ok": True,
        "needs_host": decision.needs_host,
        "model": used_model,
        "elapsed": round(elapsed, 2),
    }


async def deliver_host_reply(
    inquiry: PendingInquiry,
    host_text: str,
    update: Update,
) -> None:
    final_text = host_text
    translated = False
    if not inquiry.guest_language.lower().startswith("ko"):
        try:
            final_text = await ai_engine.translate_host_reply(
                host_reply=host_text,
                target_lang=inquiry.guest_language,
                original_question=inquiry.incoming.body,
            )
        except Exception as exc:
            logger.error("호스트 답장 번역 실패 (#%d): %s", inquiry.inquiry_id, exc)
            if inquiry.incoming.source == "demo":
                demo_store.add_event(inquiry.incoming.conversation_id, "호스트 답장 번역 실패 → 전송하지 않음")
            if update.message:
                await update.message.reply_text(
                    f"⚠️ #{inquiry.inquiry_id} 번역에 실패해서 게스트에게 전송하지 않았습니다.\n"
                    "잠시 후 알림의 [답장하기] 버튼을 눌러 다시 보내 주세요."
                )
            return
        translated = final_text.strip() != host_text.strip()

    meta = f"자동 번역({inquiry.guest_language})" if translated else "텔레그램 회신"
    ok = await pms_messenger.send_reply(
        inquiry.incoming,
        final_text,
        role="host",
        meta=meta,
    )
    if not ok:
        # 실패한 문의는 해결 처리하지 않아 다시 답장할 수 있습니다.
        if update.message:
            cause = (
                "Hospitable 전송 요청이 실패했습니다. 중복 발송을 막기 위해 에어비앤비 채팅창을 먼저 확인한 뒤, "
                "전송되지 않았다면 알림의 [답장하기] 버튼으로 다시 보내 주세요."
                if pms_messenger.live_enabled
                else "HOSPITABLE_API_TOKEN이 설정되지 않았습니다. 에어비앤비에서 직접 답장해 주세요."
            )
            await update.message.reply_text(f"⚠️ #{inquiry.inquiry_id} 전송 실패: {cause}")
        return
    inquiry.resolved = True

    if inquiry.incoming.source == "demo":
        if translated:
            demo_store.add_event(
                inquiry.incoming.conversation_id,
                f"호스트 텔레그램 답장 수신 → {inquiry.guest_language} 자동 번역 후 에어비앤비 채팅창 전송 완료"
            )
        else:
            demo_store.add_event(inquiry.incoming.conversation_id, "호스트 텔레그램 답장 수신 → 에어비앤비 채팅창 전송 완료")

    if update.message:
        confirm = (
            f"✅ #{inquiry.inquiry_id} 게스트({inquiry.incoming.guest_name})에게 "
            f"에어비앤비 답장을 전송했습니다!"
        )
        if translated:
            confirm += f"\n\n🌐 자동 번역되어 전송된 내용 ({inquiry.guest_language}):\n{final_text}"
        await update.message.reply_text(confirm)


# --- Telegram Handlers ---


def is_host_chat(chat_id: int | str | None) -> bool:
    """호스트 전용 기능은 HOST_CHAT_ID 채팅에서만 허용합니다. 설정이 없으면 모두 거부합니다."""
    return bool(HOST_CHAT_ID) and str(chat_id) == HOST_CHAT_ID


async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text(
        "안녕하세요! 스테이 OO 에어비앤비 AI 챗봇입니다.\n"
        "• 일반 질문을 보내면 게스트 모드로 바로 테스트할 수 있습니다.\n"
        "• 에어비앤비 [호스트 확인 필요] 알림이 오면 [답장하기] 버튼을 누르거나 해당 메시지에 답장(Reply)해 주세요!"
    )


async def handle_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    chat_key = str(update.effective_chat.id)
    if chat_key in _active_reply_target:
        _active_reply_target.pop(chat_key, None)
        await update.message.reply_text("답장 입력 모드를 취소했습니다.")
    else:
        await update.message.reply_text("현재 진행 중인 답장 입력이 없습니다.")


async def handle_reply_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not is_host_chat(update.effective_chat.id):
        logger.warning("호스트가 아닌 채팅의 /reply 시도 차단 (chat_id=%s)", update.effective_chat.id)
        await update.message.reply_text("호스트만 사용할 수 있는 명령입니다.")
        return
    args = context.args or []
    if len(args) < 2 or not args[0].isdigit():
        await update.message.reply_text("사용법: /reply <문의번호> <답장 내용>\n예: /reply 1 네, 오전 11시 입실 가능합니다!")
        return

    inquiry_id = int(args[0])
    host_text = " ".join(args[1:]).strip()
    inquiry = _inquiries.get(inquiry_id)
    if not inquiry:
        await update.message.reply_text(f"문의 #{inquiry_id}를 찾을 수 없습니다.")
        return
    await deliver_host_reply(inquiry, host_text, update)


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    chat_id = query.message.chat.id if query.message else None
    if not is_host_chat(chat_id):
        logger.warning("호스트가 아닌 채팅의 버튼 조작 차단 (chat_id=%s)", chat_id)
        await query.answer("호스트만 사용할 수 있습니다.", show_alert=True)
        return
    await query.answer()

    parts = query.data.split(":", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        return
    action, inquiry_id = parts[0], int(parts[1])
    inquiry = _inquiries.get(inquiry_id)
    # 버튼이 달린 알림이 이 문의의 알림이 맞는지도 확인합니다 (재시작 전의 오래된 버튼 차단).
    if not inquiry or inquiry.alert_message_id != query.message.message_id:
        await query.message.reply_text(f"문의 #{inquiry_id}는 이미 만료되었거나 찾을 수 없습니다.")
        return

    chat_key = str(query.message.chat_id)
    if action == "reply":
        _active_reply_target[chat_key] = inquiry_id
        lang_hint = (
            f"한국어로 편하게 입력하시면 {inquiry.guest_language}로 자동 번역해서 보내드립니다."
            if not inquiry.guest_language.lower().startswith("ko")
            else "입력하신 내용이 그대로 에어비앤비 채팅창에 전송됩니다."
        )
        await query.message.reply_text(
            f"✍️ 문의 #{inquiry_id} ({inquiry.incoming.guest_name}) 답장 모드입니다.\n"
            f"질문: \"{inquiry.incoming.body}\"\n\n"
            f"보낼 답장을 지금 입력해 주세요! ({lang_hint} / 취소: /cancel)"
        )
    elif action == "close":
        inquiry.resolved = True
        if _active_reply_target.get(chat_key) == inquiry_id:
            _active_reply_target.pop(chat_key, None)
        await query.message.reply_text(f"✅ 문의 #{inquiry_id}를 확인 완료로 닫았습니다.")


async def handle_telegram_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_key = str(update.effective_chat.id) if update.effective_chat else ""

    # 1) 호스트가 알림 메시지에 직접 '답장(Reply)'한 경우
    is_host = is_host_chat(chat_key)
    if is_host and update.message.reply_to_message:
        replied_id = update.message.reply_to_message.message_id
        inquiry_id = _alert_msg_to_inquiry.get(replied_id)
        if inquiry_id and inquiry_id in _inquiries:
            _active_reply_target.pop(chat_key, None)
            await deliver_host_reply(_inquiries[inquiry_id], user_text, update)
            return
        # 재시작 등으로 사라진 문의의 알림에 답장하면, 게스트 질문으로 처리하지 않고 알려 줍니다.
        if (update.message.reply_to_message.text or "").startswith("[에어비앤비"):
            await update.message.reply_text(
                "⚠️ 이 문의 정보가 서버에 남아 있지 않아 전송하지 못했습니다. 에어비앤비에서 직접 답장해 주세요."
            )
            return

    # 2) 호스트가 [✏️ 이 질문에 답장하기] 버튼을 누른 직후 입력한 경우
    if is_host and chat_key in _active_reply_target:
        inquiry_id = _active_reply_target.pop(chat_key)
        inquiry = _inquiries.get(inquiry_id)
        if inquiry:
            await deliver_host_reply(inquiry, user_text, update)
            return

    # 3) 일반 텔레그램 게스트 테스트 대화 (기존 기능 유지)
    user = update.effective_user
    guest_name = user.full_name if user else "게스트"
    logger.info("텔레그램 직접 질문 수신 (%s): %s", guest_name, user_text)

    if update.effective_chat:
        try:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.TYPING
            )
        except Exception:
            pass

    try:
        # 텔레그램 직접 대화는 공개 접점이므로 가상 숙소 정보 사용 (데모 예약은 오늘 체크인으로 간주)
        decision, used_model, elapsed = await ai_engine.analyze_guest_message(
            user_text,
            listing_path=listing_for_source("telegram"),
            checkin_date=datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d"),
        )
    except Exception as exc:
        await update.message.reply_text(FALLBACK_REPLY)
        if HOST_CHAT_ID:
            await context.bot.send_message(
                chat_id=HOST_CHAT_ID,
                text=(
                    f"[AI 응답 오류 - 호스트 직접 확인 필요]\n"
                    f"- 게스트: {guest_name}\n"
                    f"- 질문: {user_text}\n"
                    f"- 오류: {type(exc).__name__}: {exc}"
                ),
            )
        return

    logger.info(
        "텔레그램 판단 결과 (모델=%s, %.2f초): needs_host=%s / 사유=%s",
        used_model,
        elapsed,
        decision.needs_host,
        decision.reason,
    )
    await update.message.reply_text(decision.reply_text)

    if decision.needs_host and HOST_CHAT_ID:
        await context.bot.send_message(
            chat_id=HOST_CHAT_ID,
            text=(
                f"[호스트 확인 필요]\n"
                f"- 게스트: {guest_name}\n"
                f"- 질문: {user_text}\n"
                f"- 사유: {decision.reason}"
            ),
        )


# --- HTTP / Webhook Routes ---


async def route_demo_page(request: Request) -> Response:
    html = DEMO_HTML_PATH.read_text(encoding="utf-8")
    return HTMLResponse(html)


async def route_health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "telegram_mode": "webhook" if WEBHOOK_BASE_URL else "polling",
            "hospitable_live": pms_messenger.live_enabled,
            "models": [name for name, _ in MODEL_PROFILES],
        }
    )


async def route_demo_messages(request: Request) -> JSONResponse:
    conversation_id = demo_conversation_id(request.query_params.get("conversation"))
    return JSONResponse(demo_store.snapshot(conversation_id))


async def route_demo_reset(request: Request) -> JSONResponse:
    demo_store.reset(demo_conversation_id(request.query_params.get("conversation")))
    return JSONResponse({"ok": True})


def is_valid_webhook_request(request: Request) -> bool:
    """실제 Hospitable 웹훅은 비밀값(?token= 또는 X-Webhook-Secret 헤더)이 일치해야 합니다."""
    if not HOSPITABLE_WEBHOOK_SECRET:
        return False
    given = request.headers.get("X-Webhook-Secret") or request.query_params.get("token") or ""
    return hmac.compare_digest(given.encode(), HOSPITABLE_WEBHOOK_SECRET.encode())


async def route_hospitable_webhook(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON"}, status_code=400)

    incoming = parse_hospitable_webhook(payload)
    if not incoming:
        return JSONResponse({"ok": True, "ignored": True})

    if incoming.source != "demo" and not is_valid_webhook_request(request):
        logger.warning("인증되지 않은 실제 웹훅 요청 차단")
        return JSONResponse({"ok": False, "error": "Unauthorized"}, status_code=401)

    if is_duplicate_message(incoming):
        logger.info("중복 웹훅 무시 (message_id=%s)", incoming.message_id)
        return JSONResponse({"ok": True, "ignored": True, "duplicate": True})

    if incoming.source == "demo":
        result = await process_airbnb_message(incoming)
        return JSONResponse(result)

    # 실제 Hospitable 웹훅은 타임아웃 방지를 위해 즉시 200 OK를 반환하고 비동기 처리
    asyncio.create_task(process_airbnb_message(incoming))
    return JSONResponse({"ok": True, "queued": True})


async def route_telegram_webhook(request: Request) -> Response:
    secret_header = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if secret_header != TELEGRAM_WEBHOOK_SECRET:
        return Response(status_code=403)
    if not ptb_app:
        return Response(status_code=503)

    data = await request.json()
    update = Update.de_json(data=data, bot=ptb_app.bot)
    await ptb_app.update_queue.put(update)
    return Response(status_code=200)


# --- Lifespan & App Bootstrap ---


@asynccontextmanager
async def lifespan(app: Starlette):
    global ptb_app
    if not LISTING_DEMO_PATH.exists():
        raise FileNotFoundError(f"데모 숙소 정보 파일을 찾을 수 없습니다: {LISTING_DEMO_PATH}")
    if not LISTING_INFO_PATH.exists():
        logger.warning("실제 숙소 정보(listing_info.md)가 없습니다. 실제 에어비앤비 메시지는 호스트 확인으로 넘어갑니다.")
    if not HOST_CHAT_ID:
        logger.warning("HOST_CHAT_ID가 없어 텔레그램 호스트 답장 기능이 모두 차단됩니다.")
    if not HOSPITABLE_WEBHOOK_SECRET:
        logger.warning("HOSPITABLE_WEBHOOK_SECRET이 없어 실제 Hospitable 웹훅은 모두 거부됩니다.")
    if USE_REAL_LISTING_FOR_DEMO:
        logger.warning("⚠️ USE_REAL_LISTING_FOR_DEMO 켜짐: 데모/텔레그램에서 실제 숙소 정보가 노출됩니다. 공개 배포 금지!")

    ptb_app = (
        ApplicationBuilder()
        .token(TELEGRAM_TOKEN)
        .concurrent_updates(True)
        .build()
    )
    ptb_app.add_handler(CommandHandler("start", handle_start))
    ptb_app.add_handler(CommandHandler("cancel", handle_cancel))
    ptb_app.add_handler(CommandHandler("reply", handle_reply_command))
    ptb_app.add_handler(CallbackQueryHandler(handle_callback))
    ptb_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_telegram_message))

    await ptb_app.initialize()
    await ptb_app.start()

    me = await ptb_app.bot.get_me()
    if WEBHOOK_BASE_URL:
        webhook_url = f"{WEBHOOK_BASE_URL}/telegram"
        await ptb_app.bot.set_webhook(
            url=webhook_url,
            secret_token=TELEGRAM_WEBHOOK_SECRET,
            drop_pending_updates=False,  # 서버가 꺼진 동안 쌓인 답장을 버리지 않습니다.
        )
        logger.info("텔레그램 웹훅 등록 완료: %s (@%s)", webhook_url, me.username)
    else:
        await ptb_app.bot.delete_webhook(drop_pending_updates=False)
        await ptb_app.updater.start_polling(drop_pending_updates=False)
        logger.info("텔레그램 폴링 시작 완료 (@%s)", me.username)

    model_list = " -> ".join(name for name, _ in MODEL_PROFILES)
    logger.info("에어비앤비 챗봇 서버 실행 중! (포트=%d / 모델=%s)", PORT, model_list)
    if not WEBHOOK_BASE_URL:
        logger.info("에어비앤비 데모 채팅창: http://localhost:%d", PORT)

    try:
        yield
    finally:
        if ptb_app:
            if not WEBHOOK_BASE_URL and ptb_app.updater and ptb_app.updater.running:
                await ptb_app.updater.stop()
            await ptb_app.stop()
            await ptb_app.shutdown()


web_app = Starlette(
    routes=[
        Route("/", route_demo_page, methods=["GET"]),
        Route("/demo", route_demo_page, methods=["GET"]),
        Route("/health", route_health, methods=["GET"]),
        Route("/api/demo/messages", route_demo_messages, methods=["GET"]),
        Route("/api/demo/reset", route_demo_reset, methods=["POST"]),
        Route("/webhook/hospitable", route_hospitable_webhook, methods=["POST"]),
        Route("/telegram", route_telegram_webhook, methods=["POST"]),
    ],
    lifespan=lifespan,
)


def main() -> None:
    uvicorn.run(web_app, host="0.0.0.0", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
