"""
Точка входа Agent 1 — классификация объявлений Avito.

Принимает данные от оркестратора, координирует:
1. Подготовку изображений (2.1-2.2)
2. Хеш-дедупликацию (2.3)
3. Формирование промпта (2.4-2.8)
4. Вызов модели Qwen (2.9)
5. Парсинг ответа (2.10-2.11)
6. Обработку результатов (2.12-2.16)
7. Сохранение в БД (2.17-2.18)
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from src.config import AGENT1_MIN_ORIGINAL_COUNT
from src.models.agent1 import Agent1Result, PreparedData
from src.models.base import ArticleResult
from src.stages.agent1.api_client import APIFatalError, call_qwen_model
from src.stages.agent1.deduplication import deduplicate_by_hash, deduplicate_by_seller
from src.stages.agent1.parser import (
    EmptyResponseExit,
    ModelErrorExit,
    parse_model_response,
)
from src.stages.agent1.keyword_filter import filter_by_keywords
from src.stages.agent1.prepare import NoPhotosExit, prepare_images
from src.stages.agent1.processor import process_classification
from src.stages.agent1.storage import (
    DBErrorExit,
    create_reject_result,
    save_reject,
    save_results,
)

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Результат классификации артикула."""

    smart_article: str
    success: bool
    prepared_data: Optional[PreparedData] = None  # Подготовленные данные (tasks 2.1-2.8)
    agent1_result: Optional[Agent1Result] = None  # Полный результат (tasks 2.9-2.18)
    reject_reason: Optional[str] = None  # Для REJECT
    error: Optional[str] = None  # Для ошибок
    is_fatal: bool = False  # True если нужно остановить программу


async def classify_article(
    smart_article: str,
    article_result: ArticleResult,
    call_model: bool = True,
) -> ClassificationResult:
    """@alg: agent-1/start

    Точка входа Agent 1 для классификации артикула.

    Полный pipeline:
    1. Подготовка изображений (2.1-2.2)
    2. Хеш-дедупликация (2.3)
    3. Формирование промпта (2.4-2.8)
    4. Вызов модели Qwen (2.9)
    5. Парсинг ответа (2.10-2.11)
    6. Обработка результатов (2.12-2.16)
    7. Сохранение в БД (2.17-2.18)

    Args:
        smart_article: Артикул для обработки
        article_result: Результат от Avito Parser с объявлениями
        call_model: True = вызвать модель, False = только подготовка (для тестов)

    Returns:
        ClassificationResult с agent1_result или reject_reason
    """
    logger.info(
        f"Agent 1 start: {smart_article}, "
        f"{len(article_result.listings)} объявлений "
        f"(cache={article_result.from_cache}, new={article_result.newly_parsed})"
    )

    raw_response: Optional[Dict[str, Any]] = None

    try:
        # ═══════════════════════════════════════════════════════════════════
        # Фаза 1: Подготовка данных (tasks 2.1-2.8)
        # ═══════════════════════════════════════════════════════════════════

        # Шаг 1: Подготовка изображений (2.1-2.2)
        try:
            prepare_result = prepare_images(
                listings=article_result.listings,
                smart_article=smart_article,
            )
        except NoPhotosExit as e:
            # EXIT: Все объявления без фото
            logger.warning(f"Agent 1 REJECT {smart_article}: {e}")
            # Сохраняем reject в БД
            await save_reject(
                smart_article=smart_article,
                status="rejected",
                error_category="data_quality",
                reject_reason="no_photos",
                error_message=f"Все {len(article_result.listings)} объявлений без фото",
                avito_count=len(article_result.listings),
                filtered_stats={"no_photo": len(article_result.listings)},
            )
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                reject_reason="no_photos",
            )

        # Шаг 1.5: Keyword-фильтрация (до hash-dedup)
        # Объявления с признаками подделки/б/у НЕ отправляются в модель
        keyword_filter_result = filter_by_keywords(
            listings=prepare_result.listings_with_photos,
            smart_article=smart_article,
        )

        # Если ВСЕ объявления отфильтрованы по keywords — продолжаем с пустым списком
        # Это валидный результат: артикул содержит только подделки/б/у
        listings_for_dedup = keyword_filter_result.passed

        # Шаг 2: Хеш-дедупликация (2.3)
        dedup_result = deduplicate_by_hash(listings_for_dedup)

        # Шаг 2.5: Дедупликация по продавцу (ДО модели)
        # Один продавец + один артикул = одна запчасть → экономия токенов
        seller_dedup_result = deduplicate_by_seller(
            listings=dedup_result.originals,
            smart_article=smart_article,
        )

        # Формируем PreparedData
        prepared_data = PreparedData(
            smart_article=smart_article,
            listings_for_model=seller_dedup_result.originals,  # После seller-dedup
            dedup_map=dedup_result,
            listings_no_photos=prepare_result.listings_no_photos,
            total_images=prepare_result.total_images,
            original_images=prepare_result.original_images,  # Несжатые фото для reference
            keyword_rejected=keyword_filter_result.reasons,  # ID -> причина (например "Keyword: б/у")
            keyword_rejected_listings=keyword_filter_result.rejected,  # Полные данные для price/seller
            seller_duplicates=seller_dedup_result.duplicates,  # duplicate_id -> original_id
            seller_duplicates_count=seller_dedup_result.duplicates_count,
        )

        keyword_rejected_count = len(keyword_filter_result.rejected)
        seller_dup_count = seller_dedup_result.duplicates_count
        logger.info(
            f"Agent 1 prepared {smart_article}: "
            f"{len(seller_dedup_result.originals)} объявлений для модели, "
            f"{prepared_data.total_images} фото"
            + (f", {keyword_rejected_count} отфильтровано по keywords" if keyword_rejected_count else "")
            + (f", {seller_dup_count} дубликатов по продавцу" if seller_dup_count else "")
        )

        # EXIT: Все объявления отфильтрованы (без фото + б/у/подделки + дубликаты)
        # Не вызываем модель, сразу возвращаем результат с reject_reason
        if not seller_dedup_result.originals:
            logger.warning(
                f"Agent 1 REJECT {smart_article}: все объявления отфильтрованы "
                f"(keyword={keyword_rejected_count}, no_photo={len(prepare_result.listings_no_photos)})"
            )
            # Группировка keyword_stats в категории
            kw_stats = keyword_filter_result.keyword_stats
            bu_count = sum(kw_stats.get(kw, 0) for kw in ["б/у", "бу"])
            replica_count = sum(kw_stats.get(kw, 0) for kw in ["реплика", "копия", "aftermarket", "fake"])
            other_count = keyword_rejected_count - bu_count - replica_count

            # Сохраняем reject в БД
            await save_reject(
                smart_article=smart_article,
                status="rejected",
                error_category="data_quality",
                reject_reason="all_filtered_out",
                error_message=f"Все отфильтрованы: {keyword_rejected_count} keywords, {len(prepare_result.listings_no_photos)} без фото",
                avito_count=len(article_result.listings),
                filtered_stats={
                    "no_photo": len(prepare_result.listings_no_photos),
                    "keyword_bu": bu_count,
                    "keyword_replica": replica_count,
                    "keyword_other": other_count,
                },
            )
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                prepared_data=prepared_data,
                reject_reason="all_filtered_out",
            )

        # Если call_model=False, возвращаем только prepared_data (для тестов)
        if not call_model:
            return ClassificationResult(
                smart_article=smart_article,
                success=True,
                prepared_data=prepared_data,
            )

        # ═══════════════════════════════════════════════════════════════════
        # Фаза 2: Вызов модели и обработка (tasks 2.9-2.18)
        # ═══════════════════════════════════════════════════════════════════

        # Шаг 3: Вызов API (2.9)
        try:
            api_result = await call_qwen_model(prepared_data)
        except APIFatalError as e:
            # FATAL: API недоступен — остановить программу
            logger.critical(f"Agent 1 FATAL {smart_article}: {e}")
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                error=str(e),
                is_fatal=True,
            )

        if not api_result.success:
            # Определяем тип ошибки на основе raw_response
            raw_error = None
            if api_result.raw_response:
                raw_error = api_result.raw_response.get("error")

            # Категоризация ошибки
            if raw_error == "empty_content":
                reject_reason = "empty_content"
                log_msg = f"Agent 1 empty content {smart_article}: {api_result.error}"
                logger.warning(log_msg)
            elif raw_error == "empty_choices":
                reject_reason = "content_filtered"
                log_msg = f"Agent 1 content filtered {smart_article}: {api_result.error}"
                logger.warning(log_msg)
            else:
                reject_reason = "api_error"
                log_msg = f"Agent 1 API error {smart_article}: {api_result.error}"
                logger.error(log_msg)

            # Сохраняем error в БД
            await save_reject(
                smart_article=smart_article,
                status="error",
                error_category="external_service",
                reject_reason=reject_reason,
                error_message=str(api_result.error),
                avito_count=len(prepared_data.listings_for_model),
                error_type=api_result.error_type,
                retry_count=api_result.retry_count or 0,
                raw_response=api_result.raw_response,
            )
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                agent1_result=create_reject_result(
                    smart_article, reject_reason, api_result.raw_response
                ),
                reject_reason=reject_reason,
            )

        raw_response = api_result.raw_response

        # Шаг 4: Парсинг ответа (2.10-2.11)
        try:
            parse_result = parse_model_response(
                json_content=api_result.content or "",
                prepared_data=prepared_data,
                raw_api_response=raw_response,
            )
        except EmptyResponseExit as e:
            # REJECT: пустой ответ модели
            logger.warning(f"Agent 1 REJECT {smart_article}: empty response")
            # Сохраняем error в БД
            await save_reject(
                smart_article=smart_article,
                status="error",
                error_category="model_error",
                reject_reason="empty_model_response",
                error_message="Модель вернула пустой массив listings",
                avito_count=len(prepared_data.listings_for_model),
                raw_response=raw_response,
            )
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                agent1_result=create_reject_result(
                    smart_article, "empty_model_response", raw_response
                ),
                reject_reason="empty_model_response",
            )
        except ModelErrorExit as e:
            # REJECT: невалидный JSON
            logger.warning(f"Agent 1 REJECT {smart_article}: invalid response")
            # Сохраняем error в БД
            await save_reject(
                smart_article=smart_article,
                status="error",
                error_category="model_error",
                reject_reason="invalid_model_response",
                error_message=str(e),
                avito_count=len(prepared_data.listings_for_model),
                error_type=type(e).__name__,
                raw_response=raw_response,
            )
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                agent1_result=create_reject_result(
                    smart_article, "invalid_model_response", raw_response
                ),
                reject_reason="invalid_model_response",
            )

        # Шаг 5: Обработка результатов (2.12-2.16)
        processing_result = process_classification(parse_result, prepared_data)

        # Шаг 5.5: Проверка минимума оригиналов (AGENT1_MIN_ORIGINAL_COUNT = 5)
        # Артикул с недостаточным количеством оригиналов отклоняется
        if processing_result.insufficient_originals:
            logger.warning(
                f"Agent 1 REJECT {smart_article}: insufficient_originals "
                f"(count={processing_result.original_count}, min={AGENT1_MIN_ORIGINAL_COUNT})"
            )
            # Сохраняем результат в БД для анализа, но возвращаем REJECT
            try:
                agent1_result = await save_results(
                    smart_article=smart_article,
                    processing_result=processing_result,
                    raw_response=raw_response,
                )
            except DBErrorExit as e:
                # FATAL: ошибка БД — остановить программу
                logger.critical(f"Agent 1 FATAL {smart_article}: DB error (insufficient_originals) - {e}")
                return ClassificationResult(
                    smart_article=smart_article,
                    success=False,
                    error=str(e),
                    is_fatal=True,
                )

            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                prepared_data=prepared_data,
                agent1_result=agent1_result,
                reject_reason="insufficient_originals",
            )

        # Шаг 6: Сохранение в БД (2.17)
        try:
            agent1_result = await save_results(
                smart_article=smart_article,
                processing_result=processing_result,
                raw_response=raw_response,
            )
        except DBErrorExit as e:
            # FATAL: ошибка БД — остановить программу
            logger.critical(f"Agent 1 FATAL {smart_article}: DB error - {e}")
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                error=str(e),
                is_fatal=True,
            )

        # Шаг 7: Успешное завершение (2.18)
        # Диагностика: предупреждение если нет цены при наличии оригиналов
        if agent1_result.min_price_rub is None and agent1_result.original_count > 0:
            logger.warning(
                f"Agent 1 WARNING {smart_article}: no valid price found "
                f"despite {agent1_result.original_count} originals"
            )

        logger.info(
            f"Agent 1 SUCCESS {smart_article}: "
            f"originals={agent1_result.original_count}, "
            f"avito={agent1_result.avito_count}, "
            f"min_price={agent1_result.min_price_rub} RUB"
        )

        return ClassificationResult(
            smart_article=smart_article,
            success=True,
            prepared_data=prepared_data,
            agent1_result=agent1_result,
        )

    except DBErrorExit as e:
        # FATAL: ошибка БД — остановить batch
        logger.critical(f"Agent 1 FATAL {smart_article}: DB unavailable - {e}")
        return ClassificationResult(
            smart_article=smart_article,
            success=False,
            error=str(e),
            is_fatal=True,
        )
    except Exception as e:
        logger.error(f"Agent 1 error {smart_article}: {e}", exc_info=True)
        return ClassificationResult(
            smart_article=smart_article,
            success=False,
            error=str(e),
        )


async def classify_batch(
    articles_data: Dict[str, ArticleResult],
    call_model: bool = True,
) -> Dict[str, ClassificationResult]:
    """
    Пакетная классификация нескольких артикулов.

    Обрабатывает артикулы параллельно с ограничением через семафор.
    Семафор применяется в call-qwen-model (2.9) для ограничения
    параллельных вызовов API.

    При is_fatal=True в любом результате — остановка всего пакета.

    Args:
        articles_data: Dict[smart_article] -> ArticleResult
        call_model: True = вызвать модель, False = только подготовка

    Returns:
        Dict[smart_article] -> ClassificationResult
    """
    if not articles_data:
        return {}

    logger.info(f"Agent 1 batch: {len(articles_data)} артикулов")

    # Запускаем все артикулы параллельно
    tasks = [
        classify_article(smart_article, article_result, call_model=call_model)
        for smart_article, article_result in articles_data.items()
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Формируем результат
    output: Dict[str, ClassificationResult] = {}
    fatal_error: Optional[str] = None

    for (smart_article, _), result in zip(articles_data.items(), results):
        if isinstance(result, BaseException):
            output[smart_article] = ClassificationResult(
                smart_article=smart_article,
                success=False,
                error=str(result),
            )
        else:
            output[smart_article] = result
            # Проверяем на FATAL
            if result.is_fatal:
                fatal_error = result.error

    # Статистика
    success_count = sum(1 for r in output.values() if r.success)
    reject_count = sum(1 for r in output.values() if r.reject_reason)
    error_count = sum(1 for r in output.values() if r.error)

    logger.info(
        f"Agent 1 batch done: {success_count} success, "
        f"{reject_count} rejected, {error_count} errors"
    )

    # Если был FATAL — логируем критическую ошибку
    if fatal_error:
        logger.critical(f"Agent 1 batch FATAL: {fatal_error}")

    return output
