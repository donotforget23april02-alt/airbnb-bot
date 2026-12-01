import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)

HOSPITABLE_API_BASE = "https://public.api.hospitable.com/v2"


@dataclass
class IncomingAirbnbMessage:
    source: str  # "demo" | "hospitable"
    conversation_id: str
    reservation_id: str
    guest_name: str
    body: str
    message_id: str = ""
    checkin_date: str = ""  # "YYYY-MM-DD" (알 수 없으면 빈 문자열)


@dataclass
class ChatBubble:
    id: int
    role: str  # "guest" | "ai" | "host" | "system"
    text: str
    timestamp: str
    meta: str = ""


DEFAULT_DEMO_CONVERSATION = "DEMO-CONV-101"
MAX_DEMO_SESSIONS = 200


def demo_conversation_id(value: Any) -> str:
    """데모 대화 ID 형식을 검사합니다. 형식이 틀리면 기본 대화를 사용합니다."""
    text = str(value or "")
    if re.fullmatch(r"DEMO-CONV-[A-Za-z0-9-]{1,64}", text):
        return text
    return DEFAULT_DEMO_CONVERSATION


@dataclass
class DemoSession:
    seq: int = 0
    messages: list[ChatBubble] = field(default_factory=list)
    events: list[str] = field(default_factory=list)


class DemoInboxStore:
    """실제 호스트 계정이 없을 때도 Hospitable 웹훅 흐름을 100% 동일하게 시연하기 위한 인메모리 저장소.

    방문자끼리 대화가 섞이지 않도록 대화 ID별로 따로 보관합니다.
    """

    def __init__(self) -> None:
        self._sessions: OrderedDict[str, DemoSession] = OrderedDict()

    def _now(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _session(self, conversation_id: str) -> DemoSession:
        session = self._sessions.get(conversation_id)
        if session is None:
            session = self.reset(conversation_id)
        else:
            self._sessions.move_to_end(conversation_id)
        return session

    def reset(self, conversation_id: str) -> DemoSession:
        session = DemoSession()
        self._sessions[conversation_id] = session
        self._sessions.move_to_end(conversation_id)
        while len(self._sessions) > MAX_DEMO_SESSIONS:
            self._sessions.popitem(last=False)
        self.add_message(
            conversation_id,
            "system",
            "에어비앤비 게스트 채팅 시뮬레이터가 연결되었습니다. 아래에서 질문을 입력하면 실제 Hospitable 웹훅과 동일한 경로로 AI 챗봇이 응답합니다.",
            meta="DEMO-101 · 스테이 OO",
        )
        self.add_event(conversation_id, "시뮬레이터 준비 완료 (Hospitable API v2 호환 모드)")
        return session

    def add_message(self, conversation_id: str, role: str, text: str, meta: str = "") -> ChatBubble:
        session = self._session(conversation_id)
        session.seq += 1
        bubble = ChatBubble(
            id=session.seq,
            role=role,
            text=text,
            timestamp=self._now(),
            meta=meta,
        )
        session.messages.append(bubble)
        if len(session.messages) > 100:
            session.messages = session.messages[-100:]
        return bubble

    def add_event(self, conversation_id: str, text: str) -> None:
        session = self._session(conversation_id)
        session.events.append(f"[{self._now()}] {text}")
        if len(session.events) > 40:
            session.events = session.events[-40:]

    def snapshot(self, conversation_id: str) -> dict[str, Any]:
        session = self._session(conversation_id)
        return {
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "text": m.text,
                    "timestamp": m.timestamp,
                    "meta": m.meta,
                }
                for m in session.messages
            ],
            "events": session.events[-15:],
        }


def parse_hospitable_webhook(payload: dict[str, Any]) -> IncomingAirbnbMessage | None:
    """
    Hospitable API v2 `message.created` 웹훅 페이로드를 파싱합니다.
    호스트 본인이 보낸 메시지(sender_type != 'guest')는 무한 루프 방지를 위해 무시합니다.
    """
    action = str(payload.get("action") or "").lower()
    if action and action != "message.created":
        logger.info("Hospitable 비대상 이벤트 무시: %s", action)
        return None

    data = payload.get("data")
    if not isinstance(data, dict):
        return None

    sender_type = str(data.get("sender_type") or "guest").lower()
    if sender_type != "guest":
        logger.info("호스트/시스템 발신 메시지 무시 (sender_type=%s)", sender_type)
        return None

    body = str(data.get("body") or "").strip()
    if not body:
        return None

    is_demo = bool(payload.get("demo")) or str(data.get("reservation_id") or "").startswith("DEMO-")
    reservation_id = str(
        data.get("reservation_id")
        or data.get("reservation_uuid")
        or data.get("conversation_uuid")
        or "DEMO-101"
    )
    conversation_id = str(data.get("conversation_uuid") or reservation_id)
    guest_name = str(
        data.get("sender_name")
        or (data.get("sender") or {}).get("full_name")
        or "에어비앤비 게스트"
    )
    message_id = str(data.get("uuid") or payload.get("id") or "")

    if is_demo:
        conversation_id = demo_conversation_id(data.get("conversation_uuid"))

    if is_demo:
        # 데모 예약은 오늘 체크인한 것으로 간주 (한국 시간)
        checkin_date = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    else:
        # 실제 Hospitable 페이로드의 체크인 날짜 필드명은 연동 시 확인 필요 (여러 후보를 방어적으로 탐색)
        reservation = data.get("reservation") if isinstance(data.get("reservation"), dict) else {}
        raw_checkin = (
            reservation.get("check_in")
            or reservation.get("arrival_date")
            or reservation.get("checkin")
            or data.get("check_in")
            or data.get("arrival_date")
            or ""
        )
        checkin_date = str(raw_checkin)[:10]

    return IncomingAirbnbMessage(
        source="demo" if is_demo else "hospitable",
        conversation_id=conversation_id,
        reservation_id=reservation_id,
        guest_name=guest_name,
        body=body,
        message_id=message_id,
        checkin_date=checkin_date,
    )


class HospitableMessenger:
    """실제 Hospitable API v2 발송 + 데모 시뮬레이터 발송을 통합 처리하는 어댑터."""

    def __init__(self, api_token: str | None, demo_store: DemoInboxStore) -> None:
        self.api_token = (api_token or "").strip() or None
        self.demo_store = demo_store

    @property
    def live_enabled(self) -> bool:
        return bool(self.api_token)

    async def send_reply(
        self,
        incoming: IncomingAirbnbMessage,
        text: str,
        *,
        role: str = "ai",
        meta: str = "",
    ) -> bool:
        if incoming.source == "demo":
            self.demo_store.add_message(incoming.conversation_id, role, text, meta=meta)
            return True

        if not self.api_token:
            logger.warning(
                "HOSPITABLE_API_TOKEN이 설정되지 않아 실제 에어비앤비 발송을 건너뜁니다. (예약=%s)",
                incoming.reservation_id,
            )
            return False

        url = f"{HOSPITABLE_API_BASE}/reservations/{incoming.reservation_id}/messages"
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(url, headers=headers, json={"body": text})
                resp.raise_for_status()
            logger.info("Hospitable 실제 에어비앤비 답장 전송 완료 (예약=%s)", incoming.reservation_id)
            return True
        except Exception as exc:
            logger.error("Hospitable 답장 전송 실패 (예약=%s): %s", incoming.reservation_id, exc)
            return False
