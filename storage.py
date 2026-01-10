"""Сохранение результатов Agent 1 в БД."""

import asyncio
import json
import logging
from decimal import Decimal
from typing import Any, Dict, Optional

import asyncpg

from src.config import (
    AGENT1_DB_RETRY_BASE_DELAY,
    AGENT1_DB_RETRY_COUNT,
    AGENT1_SAVE_RAW_RESPONSE,
    ZAMER_SYS,
)
from src.models.agent1 import Agent1Result
from src.stages.agent1.processor import ProcessingResult
from src.stages.currency import convert_price_rub_to_usd

logger = logging.getLogger(__name__)


class DBErrorExit(Exception):
    """@alg: agent-1/exit-db-error
    FATAL: ошибка БД после всех retry.
    """

    def __init__(self, smart_article: str, error: str, data_snapshot: Optional[Dict] = None):
        self.smart_article = smart_article
        self.error = error
        self.data_snapshot = data_snapshot
        super().__init__(f"Ошибка БД для {smart_article}: {error}")


async def _save_with_retry(
    smart_article: str,
    processing_result: ProcessingResult,
    min_price_usd: Optional[Decimal],
    raw_response: Optional[Dict[str, Any]],
) -> None:
    """Сохранение в БД с retry."""
    last_error: Optional[Exception] = None

    for attempt in range(AGENT1_DB_RETRY_COUNT):
        try:
            conn = await asyncpg.connect(
                host=ZAMER_SYS.host,
                port=ZAMER_SYS.port,
                database=ZAMER_SYS.database,
                user=ZAMER_SYS.user,
                password=ZAMER_SYS.password,
                timeout=ZAMER_SYS.command_timeout,
            )

            try:
                details_json = json.dumps([
                    {
                        "avito_item_id": cl.avito_item_id,
                        "is_original": cl.is_original,
                        "is_new": cl.is_new,
                        "reason": cl.reason,
                        "duplicate_of": cl.duplicate_of,
                        "original_id": cl.original_id,
                        "price": cl.price,
                        "seller_name": cl.seller_name,
                    }
                    for cl in processing_result.classified_listings
                ], ensure_ascii=False)

                duplicate_groups_json = json.dumps([
                    {
                        "original_id": dg.original_id,
                        "duplicate_ids": dg.duplicate_ids,
                        "source": dg.source,
                    }
                    for dg in processing_result.duplicate_groups
                ], ensure_ascii=False)

                raw_response_json = None
                if AGENT1_SAVE_RAW_RESPONSE and raw_response:
                    raw_response_json = json.dumps(raw_response, ensure_ascii=False)

                if processing_result.insufficient_originals:
                    status = "rejected"
                    error_category = "business_rule"
                    reject_reason = "insufficient_originals"
                    error_message = f"Найдено {processing_result.original_count} оригиналов, минимум 5"
                else:
                    status = "success"
                    error_category = None
                    reject_reason = None
                    error_message = None

                await conn.execute(
                    """
                    INSERT INTO agent1_results (
                        smart_article,
                        status,
                        error_category,
                        reject_reason,
                        error_message,
                        avito_count,
                        original_count,
                        duplicate_groups_count,
                        min_price_rub,
                        min_price_usd,
                        insufficient_originals,
                        details,
                        duplicate_groups,
                        raw_response,
                        created_at,
                        updated_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, NOW(), NOW())
                    ON CONFLICT (smart_article) DO UPDATE SET
                        status = EXCLUDED.status,
                        error_category = EXCLUDED.error_category,
                        reject_reason = EXCLUDED.reject_reason,
                        error_message = EXCLUDED.error_message,
                        avito_count = EXCLUDED.avito_count,
                        original_count = EXCLUDED.original_count,
                        duplicate_groups_count = EXCLUDED.duplicate_groups_count,
                        min_price_rub = EXCLUDED.min_price_rub,
                        min_price_usd = EXCLUDED.min_price_usd,
                        insufficient_originals = EXCLUDED.insufficient_originals,
                        details = EXCLUDED.details,
                        duplicate_groups = EXCLUDED.duplicate_groups,
                        raw_response = EXCLUDED.raw_response,
                        updated_at = NOW()
                    """,
                    smart_article,
                    status,
                    error_category,
                    reject_reason,
                    error_message,
                    processing_result.avito_count,
                    processing_result.original_count,
                    processing_result.duplicate_groups_count,
                    processing_result.min_price_rub,
                    float(min_price_usd) if min_price_usd else None,
                    processing_result.insufficient_originals,
                    details_json,
                    duplicate_groups_json,
                    raw_response_json,
                )

                logger.info(f"DB save success: {smart_article}")
                return

            finally:
                await conn.close()

        except Exception as e:
            last_error = e
            logger.warning(
                f"DB error: {smart_article}, attempt={attempt + 1}, error={e}"
            )

            if attempt < AGENT1_DB_RETRY_COUNT - 1:
                delay = AGENT1_DB_RETRY_BASE_DELAY * (2 ** attempt)
                await asyncio.sleep(delay)

    logger.error(f"DB FATAL: {smart_article}, all attempts failed")
    raise DBErrorExit(
        smart_article=smart_article,
        error=str(last_error),
        data_snapshot={
            "avito_count": processing_result.avito_count,
            "original_count": processing_result.original_count,
        },
    )


async def save_results(
    smart_article: str,
    processing_result: ProcessingResult,
    raw_response: Optional[Dict[str, Any]] = None,
) -> Agent1Result:
    """@alg: agent-1/save-results
    Сохранение результатов в БД и формирование Agent1Result.
    """
    min_price_usd: Optional[Decimal] = None
    if processing_result.min_price_rub:
        min_price_usd = await convert_price_rub_to_usd(processing_result.min_price_rub)

    await _save_with_retry(smart_article, processing_result, min_price_usd, raw_response)

    return Agent1Result(
        smart_article=smart_article,
        success=True,
        avito_count=processing_result.avito_count,
        original_count=processing_result.original_count,
        duplicate_groups_count=processing_result.duplicate_groups_count,
        min_price_rub=processing_result.min_price_rub,
        min_price_usd=min_price_usd,
        reference_photos=processing_result.reference_photos,
        details=processing_result.classified_listings,
        duplicate_groups=processing_result.duplicate_groups,
        raw_response=raw_response,
    )


def create_reject_result(
    smart_article: str,
    reject_reason: str,
    raw_response: Optional[Dict[str, Any]] = None,
) -> Agent1Result:
    """Формирование REJECT результата."""
    return Agent1Result(
        smart_article=smart_article,
        success=False,
        reject_reason=reject_reason,
        raw_response=raw_response,
    )


async def save_reject(
    smart_article: str,
    status: str,
    error_category: str,
    reject_reason: str,
    error_message: str,
    avito_count: int = 0,
    filtered_stats: Optional[Dict[str, int]] = None,
    error_type: Optional[str] = None,
    retry_count: int = 0,
    raw_response: Optional[Dict[str, Any]] = None,
) -> None:
    """Сохранение reject/error в БД."""
    filtered_stats = filtered_stats or {}
    last_error: Optional[Exception] = None

    for attempt in range(AGENT1_DB_RETRY_COUNT):
        try:
            conn = await asyncpg.connect(
                host=ZAMER_SYS.host,
                port=ZAMER_SYS.port,
                database=ZAMER_SYS.database,
                user=ZAMER_SYS.user,
                password=ZAMER_SYS.password,
                timeout=ZAMER_SYS.command_timeout,
            )

            try:
                raw_response_json = None
                if AGENT1_SAVE_RAW_RESPONSE and raw_response:
                    raw_response_json = json.dumps(raw_response, ensure_ascii=False)

                await conn.execute(
                    """
                    INSERT INTO agent1_results (
                        smart_article,
                        status,
                        error_category,
                        reject_reason,
                        error_message,
                        avito_count,
                        filtered_no_photo,
                        filtered_keyword_bu,
                        filtered_keyword_replica,
                        filtered_keyword_other,
                        error_type,
                        retry_count,
                        raw_response,
                        created_at,
                        updated_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, NOW(), NOW())
                    ON CONFLICT (smart_article) DO UPDATE SET
                        status = EXCLUDED.status,
                        error_category = EXCLUDED.error_category,
                        reject_reason = EXCLUDED.reject_reason,
                        error_message = EXCLUDED.error_message,
                        avito_count = EXCLUDED.avito_count,
                        filtered_no_photo = EXCLUDED.filtered_no_photo,
                        filtered_keyword_bu = EXCLUDED.filtered_keyword_bu,
                        filtered_keyword_replica = EXCLUDED.filtered_keyword_replica,
                        filtered_keyword_other = EXCLUDED.filtered_keyword_other,
                        error_type = EXCLUDED.error_type,
                        retry_count = EXCLUDED.retry_count,
                        raw_response = EXCLUDED.raw_response,
                        updated_at = NOW()
                    """,
                    smart_article,
                    status,
                    error_category,
                    reject_reason,
                    error_message,
                    avito_count,
                    filtered_stats.get("no_photo", 0),
                    filtered_stats.get("keyword_bu", 0),
                    filtered_stats.get("keyword_replica", 0),
                    filtered_stats.get("keyword_other", 0),
                    error_type,
                    retry_count,
                    raw_response_json,
                )

                logger.info(f"DB save reject: {smart_article} ({reject_reason})")
                return

            finally:
                await conn.close()

        except Exception as e:
            last_error = e
            logger.warning(
                f"DB error (reject): {smart_article}, attempt={attempt + 1}, error={e}"
            )

            if attempt < AGENT1_DB_RETRY_COUNT - 1:
                delay = AGENT1_DB_RETRY_BASE_DELAY * (2 ** attempt)
                await asyncio.sleep(delay)

    logger.critical(
        f"DB FATAL (reject): {smart_article}, all {AGENT1_DB_RETRY_COUNT} attempts failed. "
        f"Last error: {last_error}"
    )
    raise DBErrorExit(
        smart_article=smart_article,
        error=str(last_error),
        data_snapshot={
            "status": status,
            "error_category": error_category,
            "reject_reason": reject_reason,
            "avito_count": avito_count,
        },
    )
