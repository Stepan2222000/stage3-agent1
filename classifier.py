"""
Точка входа Agent 1 — классификация объявлений Avito.

Принимает данные от оркестратора, координирует подготовку изображений
и хеш-дедупликацию, передаёт данные в agent1-reasoning.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Dict, Optional

from src.config import AGENT1_SEMAPHORE
from src.models.agent1 import PreparedData
from src.models.base import ArticleResult
from src.stages.agent1.deduplication import deduplicate_by_hash
from src.stages.agent1.prepare import NoPhotosExit, prepare_images

logger = logging.getLogger(__name__)

# Глобальный семафор для ограничения параллельной обработки артикулов
_semaphore: Optional[asyncio.Semaphore] = None
_semaphore_lock = asyncio.Lock()


async def _get_semaphore() -> asyncio.Semaphore:
    """Ленивая инициализация глобального семафора."""
    global _semaphore
    if _semaphore is None:
        async with _semaphore_lock:
            if _semaphore is None:
                _semaphore = asyncio.Semaphore(AGENT1_SEMAPHORE)
                logger.info(f"Agent 1 семафор инициализирован: {AGENT1_SEMAPHORE} параллельных артикулов")
    return _semaphore


@dataclass
class ClassificationResult:
    """Результат классификации артикула."""

    smart_article: str
    success: bool
    prepared_data: Optional[PreparedData] = None  # Для успешной обработки
    reject_reason: Optional[str] = None  # Для REJECT (например, "no_photos")
    error: Optional[str] = None  # Для ошибок


async def classify_article(
    smart_article: str,
    article_result: ArticleResult,
) -> ClassificationResult:
    """@alg: agent-1/start

    Точка входа Agent 1 для классификации артикула.

    Принимает данные от оркестратора (Dict[smart_article] -> ArticleResult),
    координирует:
    1. Подготовку изображений (prepare-images)
    2. Хеш-дедупликацию (deduplicate-by-hash)
    3. Передачу данных в agent1-reasoning (вне scope 2.1-2.3)

    Семафор применяется в call-qwen-model (task 2.9), не здесь.
    Здесь только подготовка данных.

    Args:
        smart_article: Артикул для обработки
        article_result: Результат от Avito Parser с объявлениями

    Returns:
        ClassificationResult с prepared_data или reject_reason
    """
    logger.info(
        f"Agent 1 start: {smart_article}, "
        f"{len(article_result.listings)} объявлений "
        f"(cache={article_result.from_cache}, new={article_result.newly_parsed})"
    )

    try:
        # Шаг 1: Подготовка изображений
        # @alg: agent-1/prepare-images (в prepare.py)
        try:
            prepare_result = prepare_images(
                listings=article_result.listings,
                smart_article=smart_article,
            )
        except NoPhotosExit as e:
            # EXIT: Все объявления без фото
            # @alg: agent-1/exit-no-photos
            logger.warning(f"Agent 1 REJECT {smart_article}: {e}")
            return ClassificationResult(
                smart_article=smart_article,
                success=False,
                reject_reason="no_photos",
            )

        # Шаг 2: Хеш-дедупликация
        # @alg: agent-1/deduplicate-by-hash (в deduplication.py)
        dedup_result = deduplicate_by_hash(prepare_result.listings_with_photos)

        # Формируем PreparedData для agent1-reasoning
        prepared_data = PreparedData(
            smart_article=smart_article,
            listings_for_model=dedup_result.originals,
            dedup_map=dedup_result,
            listings_no_photos=prepare_result.listings_no_photos,
            total_images=prepare_result.total_images,
        )

        logger.info(
            f"Agent 1 prepared {smart_article}: "
            f"{len(dedup_result.originals)} объявлений для модели "
            f"(до дедупликации: {dedup_result.total_before}), "
            f"{prepared_data.total_images} фото, "
            f"{len(prepare_result.listings_no_photos)} без фото"
        )

        return ClassificationResult(
            smart_article=smart_article,
            success=True,
            prepared_data=prepared_data,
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
) -> Dict[str, ClassificationResult]:
    """
    Пакетная классификация нескольких артикулов.

    Обрабатывает артикулы параллельно с ограничением через семафор.
    Семафор применяется в call-qwen-model (2.9), здесь без ограничения
    так как это только подготовка данных (CPU-bound, быстрая).

    Args:
        articles_data: Dict[smart_article] -> ArticleResult

    Returns:
        Dict[smart_article] -> ClassificationResult
    """
    if not articles_data:
        return {}

    logger.info(f"Agent 1 batch: {len(articles_data)} артикулов")

    # Запускаем все артикулы параллельно (подготовка быстрая)
    tasks = [
        classify_article(smart_article, article_result)
        for smart_article, article_result in articles_data.items()
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Формируем результат
    output: Dict[str, ClassificationResult] = {}
    for (smart_article, _), result in zip(articles_data.items(), results):
        if isinstance(result, Exception):
            output[smart_article] = ClassificationResult(
                smart_article=smart_article,
                success=False,
                error=str(result),
            )
        else:
            output[smart_article] = result

    # Статистика
    success_count = sum(1 for r in output.values() if r.success)
    reject_count = sum(1 for r in output.values() if r.reject_reason)
    error_count = sum(1 for r in output.values() if r.error)

    logger.info(
        f"Agent 1 batch done: {success_count} success, "
        f"{reject_count} rejected, {error_count} errors"
    )

    return output
