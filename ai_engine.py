import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

MINIMAL_THINKING = (
    types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    if hasattr(types, "ThinkingLevel")
    else None
)

MODEL_PROFILES: tuple[tuple[str, types.ThinkingConfig | None], ...] = (
    ("gemini-3.5-flash", MINIMAL_THINKING),
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.1-flash-lite", None),
)
FAILOVER_DELAYS = (0.5, 1.0)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MODEL_COOLDOWN_SECONDS = 60.0

FALLBACK_REPLY = (
    "죄송합니다. 현재 자동 응답 시스템이 잠시 혼잡하여 바로 답변드리기 어렵습니다. "
    "호스트에게 내용을 전달해 두었으니 확인 후 빠르게 안내해 드리겠습니다.\n\n"
    "Sorry, our automated assistant is temporarily busy. "
    "I have notified the host, and they will get back to you shortly."
)


class ChatbotDecision(BaseModel):
    needs_host: bool = Field(
        description="숙소 정보에 전혀 없는 내용, 환불/할인 요청, 시설 고장/컴플레인 등 호스트 확인이 필요하면 true"
    )
    reply_text: str = Field(
        description="게스트가 사용한 언어와 동일한 언어로 작성한 친절하고 간결한 답변"
    )
    reason: str = Field(
        description="판단 사유 (호스트 알림 및 로그용, 한국어 1줄)"
    )
    guest_language: str = Field(
        description="게스트가 사용한 언어 코드 (예: ko, en, ja, zh)"
    )


class AirbnbAIEngine:
    def __init__(self, api_key: str, listing_info_path: Path) -> None:
        self.listing_info_path = listing_info_path
        self._cooldown_until: dict[str, float] = {}
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=10_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    @staticmethod
    def _format_date(d: datetime) -> str:
        return f"{d.year}년 {d.month}월 {d.day}일 (월일 4자리: {d.month:02d}{d.day:02d})"

    def build_system_prompt(
        self,
        listing_path: Path | None = None,
        checkin_date: str | None = None,
    ) -> str:
        listing_info = (listing_path or self.listing_info_path).read_text(encoding="utf-8").strip()
        now_kst = datetime.now(timezone(timedelta(hours=9)))
        today_text = self._format_date(now_kst)
        checkin_text = "알 수 없음"
        if checkin_date:
            try:
                checkin_text = self._format_date(datetime.fromisoformat(str(checkin_date)[:10]))
            except ValueError:
                checkin_text = "알 수 없음"
        return f"""
당신은 에어비앤비 숙소 전담 AI 컨시어지입니다.
아래 [숙소 정보]에 적힌 사실만 근거로 게스트 질문에 답하세요.
오늘 날짜(한국 시간): {today_text}
이 게스트 예약의 체크인 날짜: {checkin_text}
도어락 비밀번호처럼 '체크인 날짜'로 정해지는 정보는 위 체크인 날짜로 계산해서 구체적인 숫자로 안내하세요.
체크인 날짜가 '알 수 없음'이면 비밀번호를 절대 추측하지 말고 needs_host를 true로 설정하세요.

[규칙]
1. 반드시 게스트가 질문한 언어와 동일한 언어(한국어→한국어, 영어→영어, 일본어→일본어)로 reply_text를 작성하고, guest_language에 언어 코드(ko/en/ja/zh 등)를 적으세요.
2. [숙소 정보]에 명시된 사실(예: "불가", "없음", "이용 방법" 등 포함)은 이미 확인된 정보이므로 needs_host를 false로 두고 친절히 안내하세요.
3. [숙소 정보]에 전혀 언급이 없는 내용(얼리 체크인 가능 여부, 레이트 체크아웃, 인원 추가, OTT/TV, 주차, 할인/환불, 분실물, 시설 고장 등)은 절대 추측하지 말고 needs_host를 true로 설정하세요.
4. needs_host가 true일 때도 반드시 게스트의 언어로 "호스트에게 확인 후 빠르게 안내해 드리겠습니다." (English: "I'll check with the host and get back to you shortly.") 취지의 정중한 안내를 작성하세요.
5. 단순 인사("안녕하세요", "Hello" 등)나 감사 표현에는 needs_host를 false로 두고 친절하게 응대하세요.

[숙소 정보]
{listing_info}
""".strip()

    def _ordered_profiles(self) -> list[tuple[str, types.ThinkingConfig | None]]:
        now = time.monotonic()
        healthy, cooling = [], []
        for profile in MODEL_PROFILES:
            if self._cooldown_until.get(profile[0], 0.0) > now:
                cooling.append(profile)
            else:
                healthy.append(profile)
        return healthy + cooling

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        if isinstance(exc, errors.APIError):
            if exc.code in RETRYABLE_STATUS_CODES:
                return True
            status = (getattr(exc, "status", None) or "").upper()
            if any(k in status for k in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED")):
                return True
        err_str = str(exc).upper()
        return any(
            code in err_str
            for code in ("503", "504", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "TIMEOUT")
        )

    def _call_decision_once(
        self,
        user_message: str,
        model_name: str,
        thinking_cfg: types.ThinkingConfig | None,
        listing_path: Path | None = None,
        checkin_date: str | None = None,
    ) -> ChatbotDecision:
        cfg_kwargs: dict = {
            "system_instruction": self.build_system_prompt(listing_path, checkin_date),
            "response_mime_type": "application/json",
            "response_schema": ChatbotDecision,
            "temperature": 0.2,
        }
        if thinking_cfg is not None:
            cfg_kwargs["thinking_config"] = thinking_cfg

        response = self.client.models.generate_content(
            model=model_name,
            contents=user_message,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        if isinstance(response.parsed, ChatbotDecision):
            return response.parsed
        if response.text:
            return ChatbotDecision.model_validate_json(response.text)
        raise ValueError("Gemini 응답이 비어 있습니다.")

    async def analyze_guest_message(
        self,
        user_message: str,
        listing_path: Path | None = None,
        checkin_date: str | None = None,
    ) -> tuple[ChatbotDecision, str, float]:
        profiles = self._ordered_profiles()
        max_attempts = len(profiles)
        started_at = time.monotonic()
        last_error: Exception | None = None

        for idx, (model_name, thinking_cfg) in enumerate(profiles):
            attempt = idx + 1
            try:
                decision = await asyncio.to_thread(
                    self._call_decision_once,
                    user_message,
                    model_name,
                    thinking_cfg,
                    listing_path,
                    checkin_date,
                )
                self._cooldown_until.pop(model_name, None)
                return decision, model_name, time.monotonic() - started_at
            except Exception as exc:
                last_error = exc
                if self._is_retryable(exc):
                    self._cooldown_until[model_name] = time.monotonic() + MODEL_COOLDOWN_SECONDS
                    if attempt < max_attempts:
                        delay = FAILOVER_DELAYS[min(idx, len(FAILOVER_DELAYS) - 1)]
                        next_model = profiles[idx + 1][0]
                        logger.warning(
                            "Gemini 일시 오류 (시도 %d/%d, 모델=%s): %s -> %.1f초 후 %s로 전환",
                            attempt,
                            max_attempts,
                            model_name,
                            exc,
                            delay,
                            next_model,
                        )
                        await asyncio.sleep(delay)
                        continue
                logger.error("Gemini 호출 최종 실패 (시도 %d/%d, 모델=%s): %s", attempt, max_attempts, model_name, exc)
                raise

        assert last_error is not None
        raise last_error

    def _call_translate_once(
        self,
        host_reply: str,
        target_lang: str,
        original_question: str,
        model_name: str,
        thinking_cfg: types.ThinkingConfig | None,
    ) -> str:
        prompt = (
            f"당신은 에어비앤비 호스트의 답장을 게스트에게 자연스럽고 정중하게 번역해 전달하는 도우미입니다.\n"
            f"- 게스트 원래 질문: {original_question}\n"
            f"- 호스트 답장 원문: {host_reply}\n"
            f"- 목표 언어 코드: {target_lang}\n"
            f"규칙: 번역된 메시지 본문만 출력하세요. 따옴표나 설명을 덧붙이지 마세요."
        )
        cfg_kwargs: dict = {"temperature": 0.2}
        if thinking_cfg is not None:
            cfg_kwargs["thinking_config"] = thinking_cfg

        response = self.client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        text = (response.text or "").strip()
        if not text:
            raise ValueError("번역 결과가 비어 있습니다.")
        return text

    async def translate_host_reply(
        self, host_reply: str, target_lang: str, original_question: str
    ) -> str:
        """번역에 실패하면 예외를 발생시킵니다. 원문이 게스트에게 그대로 가지 않도록 하기 위해서입니다."""
        lang = (target_lang or "ko").strip().lower()
        if lang.startswith("ko"):
            return host_reply

        profiles = self._ordered_profiles()
        for idx, (model_name, thinking_cfg) in enumerate(profiles):
            try:
                translated = await asyncio.to_thread(
                    self._call_translate_once,
                    host_reply,
                    lang,
                    original_question,
                    model_name,
                    thinking_cfg,
                )
                self._cooldown_until.pop(model_name, None)
                return translated
            except Exception as exc:
                if self._is_retryable(exc) and idx + 1 < len(profiles):
                    self._cooldown_until[model_name] = time.monotonic() + MODEL_COOLDOWN_SECONDS
                    await asyncio.sleep(0.5)
                    continue
                logger.warning("호스트 답장 번역 실패: %s", exc)
                raise
        raise RuntimeError("번역에 사용할 모델이 없습니다.")
