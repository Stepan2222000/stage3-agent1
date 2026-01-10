"""Дедупликация изображений для Agent 1."""

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from src.models.agent1 import DeduplicationMap, PreparedListing

logger = logging.getLogger(__name__)


@dataclass
class SellerDeduplicationResult:
    """Результат дедупликации по продавцу."""
    originals: List[PreparedListing]
    duplicates: Dict[str, str]
    duplicates_count: int


def deduplicate_by_seller(
    listings: List[PreparedListing],
    smart_article: str,
) -> SellerDeduplicationResult:
    """@alg: agent-1/deduplicate-by-seller
    Дедупликация по продавцу ДО вызова модели. Один продавец = одна запчасть.
    """
    if not listings:
        return SellerDeduplicationResult([], {}, 0)

    seller_groups: Dict[str, List[PreparedListing]] = defaultdict(list)

    for listing in listings:
        key = listing.seller_name if listing.seller_name else f"__no_seller_{listing.avito_item_id}"
        seller_groups[key].append(listing)

    originals: List[PreparedListing] = []
    duplicates: Dict[str, str] = {}

    for seller, group in seller_groups.items():
        if len(group) == 1:
            originals.append(group[0])
            continue

        sorted_group = sorted(group, key=lambda x: (x.price, x.avito_item_id))

        original = sorted_group[0]
        originals.append(original)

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


def deduplicate_by_hash(listings: List[PreparedListing]) -> DeduplicationMap:
    """@alg: agent-1/deduplicate-by-hash
    Группировка объявлений по SHA256 хешам фото. Из дубликатов выбирается с минимальной ценой.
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

    hash_groups: Dict[str, List[PreparedListing]] = defaultdict(list)
    listings_without_photos: List[PreparedListing] = []

    for listing in listings:
        if not listing.images:
            listings_without_photos.append(listing)
            continue

        first_image_hash = listing.images[0].image_hash
        hash_groups[first_image_hash].append(listing)

    originals: List[PreparedListing] = []
    duplicates: Dict[str, str] = {}

    for image_hash, group in hash_groups.items():
        if len(group) == 1:
            originals.append(group[0])
        else:
            sorted_group = sorted(group, key=lambda x: (x.price, x.avito_item_id))
            original = sorted_group[0]
            originals.append(original)

            for duplicate in sorted_group[1:]:
                duplicates[duplicate.avito_item_id] = original.avito_item_id

            logger.debug(
                f"Группа хеша {image_hash[:8]}...: "
                f"{len(group)} объявлений, оригинал={original.avito_item_id} "
                f"(цена={original.price}), дубликатов={len(group) - 1}"
            )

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
