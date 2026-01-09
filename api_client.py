"""
API клиент для VLM модели (классификация запчастей).

Реализует вызов модели с retry, exponential backoff и семафором.
Провайдер и модель настраиваются в config.py.
"""

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncOpenAI, APIConnectionError, APIError, APITimeoutError, RateLimitError

from src.config import (
    AGENT1_MAX_TOKENS,
    AGENT1_MODEL,
    AGENT1_RETRY_BASE_DELAY,
    AGENT1_RETRY_COUNT,
    AGENT1_SEMAPHORE,
    AGENT1_TEMPERATURE,
    AGENT1_TIMEOUT,
    AGENT1_TOP_P,
    VLM_API_KEY,
    VLM_BASE_URL,
)
from src.models.agent1 import PreparedData
from src.stages.agent1.prompt import build_prompt

logger = logging.getLogger(__name__)

# Глобальный семафор для ограничения параллельных вызовов API
_api_semaphore: Optional[asyncio.Semaphore] = None
_semaphore_lock = asyncio.Lock()


class APIFatalError(Exception):
    """FATAL: API полностью недоступен после всех retry.

    При этой ошибке программа должна остановиться.
    Уже обработанные артикулы остаются в БД.
    """

    def __init__(self, message: str, last_error: Optional[Exception] = None):
        self.last_error = last_error
        super().__init__(message)


@dataclass
class APICallResult:
    """Результат вызова API."""

    success: bool
    content: Optional[str] = None  # JSON строка ответа
    raw_response: Optional[Dict[str, Any]] = None  # Полный ответ для отладки
    error: Optional[str] = None
    error_type: Optional[str] = None  # Класс исключения (APITimeoutError, RateLimitError и т.д.)
    retry_count: int = 0  # Сколько retry было сделано


async def _get_api_semaphore() -> asyncio.Semaphore:
    """Ленивая инициализация семафора для API вызовов."""
    global _api_semaphore
    if _api_semaphore is None:
        async with _semaphore_lock:
            if _api_semaphore is None:
                _api_semaphore = asyncio.Semaphore(AGENT1_SEMAPHORE)
                logger.info(f"API семафор инициализирован: {AGENT1_SEMAPHORE} параллельных вызовов")
    return _api_semaphore


def _should_retry(error: Exception) -> bool:
    """Определяет нужно ли делать retry для данной ошибки.

    Retry для: connection errors, timeouts, 429 (rate limit), 500, 503, 504 (server errors)
    НЕ retry для: 400 (bad request), 403 (forbidden)
    """
    if isinstance(error, APIConnectionError):
        return True  # Ошибки соединения — всегда retry
    if isinstance(error, RateLimitError):
        return True
    if isinstance(error, APITimeoutError):
        return True
    if isinstance(error, APIError):
        status = getattr(error, "status_code", None)
        if status in (429, 500, 503, 504):
            return True
        if status in (400, 403):
            return False
    return False


def _calculate_delay(attempt: int, base_delay: float) -> float:
    """Вычисляет задержку с exponential backoff и jitter.

    Формула: base_delay * 2^attempt + random jitter (0-1 сек)
    """
    delay = base_delay * (2 ** attempt)
    jitter = random.uniform(0, 1)
    return delay + jitter


async def call_qwen_model(prepared_data: PreparedData) -> APICallResult:
    """@alg: agent-1/call-qwen-model

    Вызов VLM API с промптом для классификации.

    Использует OpenAI-совместимый SDK. Провайдер настраивается в config.py.
    Реализует retry с exponential backoff для ошибок 429/500/503/504.
    Семафор ограничивает параллельные вызовы.

    При полной недоступности API (после всех retry) — FATAL.
    Программа останавливается, текущий артикул не считается REJECT.

    Args:
        prepared_data: Подготовленные данные с объявлениями и фото

    Returns:
        APICallResult с JSON ответом или ошибкой

    Raises:
        APIFatalError: Если API недоступен после всех retry
    """
    semaphore = await _get_api_semaphore()

    async with semaphore:
        logger.info(
            f"API call start: {prepared_data.smart_article}, "
            f"{len(prepared_data.listings_for_model)} объявлений, "
            f"{prepared_data.total_images} фото"
        )

        # Формируем промпт
        prompt_messages = build_prompt(prepared_data)
        messages = prompt_messages.to_messages_list()

        # Создаём клиент с правильными таймаутами
        # AGENT1_TIMEOUT используется для read (ожидание ответа модели)
        # write увеличен для отправки больших payload с изображениями
        timeout = httpx.Timeout(
            connect=30.0,                    # 30 сек на подключение
            read=float(AGENT1_TIMEOUT),      # 300 сек на ожидание ответа
            write=120.0,                     # 2 мин на отправку данных
            pool=60.0                        # пул соединений
        )
        client = AsyncOpenAI(
            api_key=VLM_API_KEY,
            base_url=VLM_BASE_URL,
            timeout=timeout,
            max_retries=0,  # Отключаем внутренние retry SDK, используем наши
        )

        last_error: Optional[Exception] = None
        retry_count = 0

        for attempt in range(AGENT1_RETRY_COUNT + 1):
            try:
                logger.debug(f"API attempt {attempt + 1}/{AGENT1_RETRY_COUNT + 1}")

                # JSON формат запрашивается в system prompt
                # (response_format не поддерживается Qwen2.5-VL-7B)
                response = await client.chat.completions.create(
                    model=AGENT1_MODEL,
                    messages=messages,
                    temperature=AGENT1_TEMPERATURE,
                    max_tokens=AGENT1_MAX_TOKENS,
                    top_p=AGENT1_TOP_P,
                    # OpenRouter: указываем провайдера Nebius Token Factory
                    extra_body={"provider": {"order": ["Nebius"]}},
                )

                # Проверка на пустой choices (content filter провайдера)
                if not response.choices:
                    logger.warning(
                        f"API returned empty choices: {prepared_data.smart_article} "
                        "(possible content filter)"
                    )
                    return APICallResult(
                        success=False,
                        error="Empty choices from API (content filter)",
                        raw_response={
                            "id": response.id if hasattr(response, 'id') else None,
                            "model": response.model if hasattr(response, 'model') else None,
                            "usage": {
                                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                                "completion_tokens": 0,
                                "total_tokens": response.usage.prompt_tokens if response.usage else 0,
                            },
                            "content": None,
                            "error": "empty_choices",
                        },
                        retry_count=retry_count,
                    )

                # Успешный ответ
                content = response.choices[0].message.content

                # Проверка на пустой контент (возможна фильтрация провайдером)
                if not content or not content.strip():
                    total_tokens = response.usage.total_tokens if response.usage else 0
                    logger.warning(
                        f"API returned empty content: {prepared_data.smart_article}, "
                        f"tokens={total_tokens} (possible content filter or truncation)"
                    )
                    return APICallResult(
                        success=False,
                        error="Empty content from API (possible content filter or truncation)",
                        raw_response={
                            "id": response.id,
                            "model": response.model,
                            "usage": {
                                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                                "total_tokens": total_tokens,
                            },
                            "content": None,
                            "error": "empty_content",
                        },
                        retry_count=retry_count,
                    )

                raw_response = {
                    "id": response.id,
                    "model": response.model,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                        "total_tokens": response.usage.total_tokens if response.usage else 0,
                    },
                    "content": content,
                }

                logger.info(
                    f"API call success: {prepared_data.smart_article}, "
                    f"tokens={raw_response['usage']['total_tokens']}, "
                    f"retries={retry_count}"
                )

                return APICallResult(
                    success=True,
                    content=content,
                    raw_response=raw_response,
                    retry_count=retry_count,
                )

            except Exception as e:
                last_error = e
                error_type = type(e).__name__
                error_msg = str(e)

                logger.warning(
                    f"API error: {prepared_data.smart_article}, "
                    f"attempt={attempt + 1}, error={error_type}: {error_msg}"
                )

                # Проверяем нужно ли retry
                if not _should_retry(e):
                    logger.error(
                        f"API error not retryable: {error_type}, "
                        f"aborting {prepared_data.smart_article}"
                    )
                    return APICallResult(
                        success=False,
                        error=f"{error_type}: {error_msg}",
                        error_type=error_type,
                        retry_count=retry_count,
                    )

                # Если есть ещё попытки — ждём и retry
                if attempt < AGENT1_RETRY_COUNT:
                    delay = _calculate_delay(attempt, AGENT1_RETRY_BASE_DELAY)
                    logger.info(f"Retry in {delay:.1f}s...")
                    await asyncio.sleep(delay)
                    retry_count += 1

        # Все retry исчерпаны — FATAL
        logger.critical(
            f"API FATAL: {prepared_data.smart_article}, "
            f"all {AGENT1_RETRY_COUNT + 1} attempts failed"
        )
        raise APIFatalError(
            f"VLM API недоступен после {AGENT1_RETRY_COUNT + 1} попыток. "
            f"Последняя ошибка: {last_error}",
            last_error=last_error,
        )
