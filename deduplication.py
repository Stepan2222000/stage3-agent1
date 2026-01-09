"""
Дедупликация изображений для Agent 1.

Два уровня дедупликации ДО вызова модели:
1. Хеш-дедупликация — по SHA256 хешам фото
2. Seller-дедупликация — один продавец + один артикул = одна запчасть
"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from src.models.agent1 import DeduplicationMap, PreparedListing

logger = logging.getLogger(__name__)


# =============================================================================
# Seller-дедупликация (уровень 2, ДО модели)
# =============================================================================


@dataclass
class SellerDeduplicationResult:
    """Результат дедупликации по продавцу."""

    originals: List[PreparedListing]  # Уникальные объявления
    duplicates: Dict[str, str]  # duplicate_id -> original_id
    duplicates_count: int  # Количество отфильтрованных


def deduplicate_by_seller(
    listings: List[PreparedListing],
    smart_article: str,
) -> SellerDeduplicationResult:
    """@alg: agent-1/deduplicate-by-seller

    Дедупликация по продавцу ДО вызова модели.

    Логика:
    - Группируем по seller_name
    - Один продавец + один артикул = одна запчасть
    - Оставляем объявление с минимальной ценой
    - Остальные отбрасываем

    Объявления без seller_name считаются уникальными.

    Args:
        listings: Список объявлений после хеш-дедупликации
        smart_article: Артикул (для логирования)

    Returns:
        SellerDeduplicationResult с уникальными объявлениями
    """
    if not listings:
        return SellerDeduplicationResult([], {}, 0)

    # Группируем по продавцу
    seller_groups: Dict[str, List[PreparedListing]] = defaultdict(list)

    for listing in listings:
        # Без seller_name — каждое уникально
        key = listing.seller_name if listing.seller_name else f"__no_seller_{listing.avito_item_id}"
        seller_groups[key].append(listing)

    originals: List[PreparedListing] = []
    duplicates: Dict[str, str] = {}

    for seller, group in seller_groups.items():
        if len(group) == 1:
            originals.append(group[0])
            continue

        # Сортируем по цене (минимальная первая), при равенстве — по ID (стабильность)
        sorted_group = sorted(group, key=lambda x: (x.price, x.avito_item_id))

        # Первый — оригинал
        original = sorted_group[0]
        originals.append(original)

        # Остальные — дубликаты
        for dup in sorted_group[1:]:
            duplicates[dup.avito_item_id] = original.avito_item_id

    duplicates_count = len(duplicates)

    logger.info(
        f"Seller dedup {smart_article}: "
        f"{len(listings)} -> {len(originals)} объявлений, "
        f"{duplicates_count} дубликатов по продавцу"
    )

    return SellerDeduplicationResult(
        originals=originals,
        duplicates=duplicates,
        duplicates_count=duplicates_count,
    )


# =============================================================================
# Хеш-дедупликация (уровень 1, ДО модели)
# =============================================================================


def deduplicate_by_hash(listings: List[PreparedListing]) -> DeduplicationMap:
    """@alg: agent-1/deduplicate-by-hash

    Группировка объявлений по SHA256 хешам их фото.
    Из группы дубликатов выбирается объявление с минимальной ценой.

    Алгоритм:
    1. Сгруппировать объявления по хешам их фото
    2. Если у N объявлений одинаковый хеш — (N-1) дубликаты
    3. Из группы дубликатов выбрать объявление с минимальной ценой
    4. Сохранить связи: duplicate_id -> original_id

    Граничные случаи:
    - Одно объявление без дубликатов: проходит напрямую
    - Все фото уникальны: все проходят в модель
    - Несколько объявлений с одинаковым хешем: выбираем с мин. ценой

    Args:
        listings: Список PreparedListing с заполненными images

    Returns:
        DeduplicationMap с оригиналами и связями дубликатов
    """
    if not listings:
        logger.debug("deduplicate_by_hash: пустой список объявлений")
        return DeduplicationMap(
            originals=[],
            duplicates={},
            total_before=0,
            total_after=0,
        )

    total_before = len(listings)

    # Шаг 1: Группировка по хешам фото
    # Ключ: SHA256 хеш первого фото (основной идентификатор)
    # Значение: список объявлений с этим хешем
    hash_groups: Dict[str, List[PreparedListing]] = defaultdict(list)

    # Объявления без фото — особый случай (уже помечены как is_fake_no_photos)
    listings_without_photos: List[PreparedListing] = []

    for listing in listings:
        if not listing.images:
            # Без фото — не участвует в дедупликации по хешу
            listings_without_photos.append(listing)
            continue

        # Используем хеш первого фото как ключ группы
        first_image_hash = listing.images[0].image_hash
        hash_groups[first_image_hash].append(listing)

    # Шаг 2: Выбор оригинала из каждой группы
    originals: List[PreparedListing] = []
    duplicates: Dict[str, str] = {}  # duplicate_id -> original_id

    for image_hash, group in hash_groups.items():
        if len(group) == 1:
            # Уникальное фото — без дубликатов
            originals.append(group[0])
        else:
            # Группа дубликатов — выбираем с минимальной ценой
            # Сортировка: по цене (возрастание), при равенстве — по avito_item_id (стабильность)
            sorted_group = sorted(group, key=lambda x: (x.price, x.avito_item_id))
            original = sorted_group[0]
            originals.append(original)

            # Остальные — дубликаты
            for duplicate in sorted_group[1:]:
                duplicates[duplicate.avito_item_id] = original.avito_item_id

            logger.debug(
                f"Группа хеша {image_hash[:8]}...: "
                f"{len(group)} объявлений, оригинал={original.avito_item_id} "
                f"(цена={original.price}), дубликатов={len(group) - 1}"
            )

    # Добавляем объявления без фото (они уже помечены как подделки)
    originals.extend(listings_without_photos)

    total_after = len(originals)
    duplicates_count = len(duplicates)

    logger.info(
        f"Хеш-дедупликация: {total_before} -> {total_after} объявлений "
        f"(удалено {duplicates_count} дубликатов, {len(listings_without_photos)} без фото)"
    )

    return DeduplicationMap(
        originals=originals,
        duplicates=duplicates,
        total_before=total_before,
        total_after=total_after,
    )
