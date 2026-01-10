"""Обработка результатов классификации от модели."""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.config import AGENT1_MIN_ORIGINAL_COUNT
from src.models.agent1 import (
    ClassifiedListing,
    DuplicateGroup,
    ModelResponse,
    PreparedData,
    PreparedListing,
)
from src.stages.agent1.parser import ParseResult

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Результат обработки классификации."""
    classified_listings: List[ClassifiedListing] = field(default_factory=list)
    duplicate_groups: List[DuplicateGroup] = field(default_factory=list)
    unique_original_ids: Set[str] = field(default_factory=set)
    avito_count: int = 0
    original_count: int = 0
    duplicate_groups_count: int = 0
    min_price_rub: Optional[int] = None
    reference_photos: List[bytes] = field(default_factory=list)
    insufficient_originals: bool = False
    warnings: List[str] = field(default_factory=list)


class UnionFind:
    """Union-Find структура для объединения групп дубликатов."""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1

    def get_groups(self) -> Dict[str, List[str]]:
        """Возвращает все группы: root -> members."""
        groups: Dict[str, List[str]] = defaultdict(list)
        for x in self.parent:
            groups[self.find(x)].append(x)
        return dict(groups)


def classify_listings(
    model_response: ModelResponse,
    prepared_data: PreparedData,
) -> Dict[str, ClassifiedListing]:
    """@alg: agent-1/classify-listings
    Применение результатов классификации к объявлениям.
    """
    listings_index: Dict[str, PreparedListing] = {
        listing.avito_item_id: listing
        for listing in prepared_data.listings_for_model
    }

    classified: Dict[str, ClassifiedListing] = {}

    for result in model_response.listings:
        item_id = result.avito_item_id
        original_listing = listings_index.get(item_id)
        price = original_listing.price if original_listing else 0
        seller_name = original_listing.seller_name if original_listing else ""

        classified[item_id] = ClassifiedListing(
            avito_item_id=item_id,
            is_original=result.is_original,
            is_new=result.is_new,
            reason=result.reason,
            duplicate_of=result.duplicate_of,
            price=price,
            seller_name=seller_name,
        )

    for no_photo_id in prepared_data.listings_no_photos:
        if no_photo_id not in classified:
            original_listing = listings_index.get(no_photo_id)
            classified[no_photo_id] = ClassifiedListing(
                avito_item_id=no_photo_id,
                is_original=False,
                is_new=False,
                reason="Нет фото — невозможно проверить подлинность",
                price=original_listing.price if original_listing else 0,
                seller_name=original_listing.seller_name if original_listing else "",
            )

    for listing in prepared_data.keyword_rejected_listings:
        item_id = listing.avito_item_id
        if item_id not in classified:
            reason = prepared_data.keyword_rejected.get(item_id, "Keyword filter")
            classified[item_id] = ClassifiedListing(
                avito_item_id=item_id,
                is_original=False,
                is_new=False,
                reason=reason,
                price=listing.price,
                seller_name=listing.seller_name,
            )

    logger.info(f"Classify: {len(classified)} объявлений классифицировано")
    return classified


def detect_visual_duplicates(
    classified: Dict[str, ClassifiedListing],
    prepared_data: PreparedData,
    model_response: ModelResponse,
) -> Tuple[List[DuplicateGroup], Dict[str, str], List[str]]:
    """@alg: agent-1/detect-visual-duplicates
    Объединение уровней дедупликации в единый граф (хеш + визуальные + текстовые).
    """
    uf = UnionFind()
    warnings: List[str] = []
    valid_ids = set(classified.keys())

    for item_id in valid_ids:
        uf.find(item_id)

    for dup_id, orig_id in prepared_data.dedup_map.duplicates.items():
        if dup_id in valid_ids and orig_id in valid_ids:
            uf.union(dup_id, orig_id)

    for result in model_response.listings:
        if result.duplicate_of:
            item_id = result.avito_item_id
            dup_of = result.duplicate_of

            if dup_of not in valid_ids:
                warnings.append(f"Галлюцинация: duplicate_of={dup_of} для {item_id} не существует")
                logger.warning(f"Hallucinated duplicate_of: {item_id} -> {dup_of}")
                continue

            if item_id in valid_ids:
                uf.union(item_id, dup_of)

    raw_groups = uf.get_groups()

    duplicate_groups: List[DuplicateGroup] = []
    original_mapping: Dict[str, str] = {}

    for root, members in raw_groups.items():
        if len(members) == 1:
            continue

        sorted_members = sorted(
            members,
            key=lambda x: (classified[x].price, x)
        )

        original_id = sorted_members[0]
        duplicate_ids = sorted_members[1:]

        source = "mixed"

        duplicate_groups.append(DuplicateGroup(
            original_id=original_id,
            duplicate_ids=duplicate_ids,
            source=source,
        ))

        for dup_id in duplicate_ids:
            original_mapping[dup_id] = original_id
            classified[dup_id].original_id = original_id

    logger.info(
        f"Dedup: {len(duplicate_groups)} групп дубликатов, "
        f"{len(original_mapping)} дубликатов -> оригиналов"
    )

    if warnings:
        logger.warning(f"Dedup warnings: {len(warnings)}")

    return duplicate_groups, original_mapping, warnings


def select_reference_photos(
    model_response: ModelResponse,
    prepared_data: PreparedData,
    classified: Dict[str, ClassifiedListing],
) -> List[bytes]:
    """@alg: agent-1/select-reference-photos
    Выбор эталонных фото из ответа модели. Используются ОРИГИНАЛЬНЫЕ (несжатые) изображения.
    """
    reference_photos: List[bytes] = []
    warnings: List[str] = []

    photo_index: Dict[Tuple[str, int], bytes] = prepared_data.original_images or {}

    for ref in model_response.reference_photos:
        item_id = ref.avito_item_id
        image_order = ref.image_order

        if item_id not in classified:
            warnings.append(f"reference_photo: ID {item_id} не существует")
            continue

        if not classified[item_id].is_original:
            warnings.append(f"reference_photo: {item_id} не оригинал")
            continue

        key = (item_id, image_order)
        if key not in photo_index:
            warnings.append(f"reference_photo: фото {item_id}/{image_order} не найдено")
            continue

        reference_photos.append(photo_index[key])

    if not reference_photos:
        logger.info(
            "No reference_photos from model "
            "(expected for insufficient_originals or no valid photos)"
        )

    logger.info(f"Reference photos: {len(reference_photos)} фото выбрано")
    if warnings:
        logger.warning(f"Reference photos warnings: {warnings}")

    return reference_photos


def calculate_min_price(
    classified: Dict[str, ClassifiedListing],
    original_mapping: Dict[str, str],
) -> Optional[int]:
    """@alg: agent-1/calculate-min-price
    Вычисление минимальной цены среди уникальных оригиналов (в рублях).
    """
    min_price: Optional[int] = None

    for item_id, cl in classified.items():
        if not cl.is_original:
            continue

        if item_id in original_mapping:
            continue

        if cl.price > 0:
            if min_price is None or cl.price < min_price:
                min_price = cl.price

    logger.info(f"Min price: {min_price} RUB")
    return min_price


def count_unique_originals(
    classified: Dict[str, ClassifiedListing],
    original_mapping: Dict[str, str],
) -> Tuple[int, int, bool]:
    """@alg: agent-1/count-unique-originals
    Подсчёт уникальных оригиналов после дедупликации. Проверка порога MIN_ORIGINAL_COUNT.
    """
    avito_count = len(classified)
    original_count = 0

    for item_id, cl in classified.items():
        if not cl.is_original:
            continue

        if item_id in original_mapping:
            continue

        original_count += 1

    insufficient = original_count < AGENT1_MIN_ORIGINAL_COUNT

    logger.info(
        f"Count: avito_count={avito_count}, original_count={original_count}, "
        f"insufficient={insufficient} (min={AGENT1_MIN_ORIGINAL_COUNT})"
    )

    return avito_count, original_count, insufficient


def process_classification(
    parse_result: ParseResult,
    prepared_data: PreparedData,
) -> ProcessingResult:
    """Полная обработка результатов классификации."""
    model_response = parse_result.model_response
    if model_response is None:
        raise ValueError("model_response is None")

    warnings = list(parse_result.warnings)

    classified = classify_listings(model_response, prepared_data)

    duplicate_groups, original_mapping, dedup_warnings = detect_visual_duplicates(
        classified, prepared_data, model_response
    )

    warnings.extend(dedup_warnings)

    avito_count, original_count, insufficient = count_unique_originals(
        classified, original_mapping
    )

    min_price_rub = calculate_min_price(classified, original_mapping)

    if not insufficient:
        reference_photos = select_reference_photos(
            model_response, prepared_data, classified
        )
    else:
        reference_photos = []
        logger.info(
            f"Skipping reference_photos: insufficient_originals "
            f"(count={original_count}, min={AGENT1_MIN_ORIGINAL_COUNT})"
        )

    unique_original_ids = set()
    for item_id, cl in classified.items():
        if cl.is_original and item_id not in original_mapping:
            unique_original_ids.add(item_id)

    return ProcessingResult(
        classified_listings=list(classified.values()),
        duplicate_groups=duplicate_groups,
        unique_original_ids=unique_original_ids,
        avito_count=avito_count,
        original_count=original_count,
        duplicate_groups_count=len(duplicate_groups),
        min_price_rub=min_price_rub,
        reference_photos=reference_photos,
        insufficient_originals=insufficient,
        warnings=warnings,
    )
