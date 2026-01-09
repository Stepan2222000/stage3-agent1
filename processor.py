"""
Обработка результатов классификации от модели.

Объединяет 4 уровня дедупликации, выбирает эталонные фото,
вычисляет минимальную цену, подсчитывает оригиналы.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.config import AGENT1_MIN_ORIGINAL_COUNT
from src.models.agent1 import (
    ClassifiedListing,
    DeduplicationMap,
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

    # Классифицированные объявления
    classified_listings: List[ClassifiedListing] = field(default_factory=list)

    # Группы дубликатов
    duplicate_groups: List[DuplicateGroup] = field(default_factory=list)

    # Уникальные оригиналы (после всей дедупликации)
    unique_original_ids: Set[str] = field(default_factory=set)

    # Статистика
    avito_count: int = 0  # Всего объявлений от парсера
    original_count: int = 0  # Уникальных оригиналов
    duplicate_groups_count: int = 0

    # Минимальная цена среди оригиналов
    min_price_rub: Optional[int] = None

    # Эталонные фото (бинарные данные)
    reference_photos: List[bytes] = field(default_factory=list)

    # Флаг недостаточно оригиналов (для Orchestrator)
    insufficient_originals: bool = False

    # Предупреждения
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
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        # Union by rank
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

    Для каждого объявления из ответа модели создаёт ClassifiedListing
    с информацией is_original, is_new, reason, duplicate_of.

    Также добавляет цену и seller_name из исходных данных.

    Args:
        model_response: Валидированный ответ модели
        prepared_data: Исходные данные с объявлениями

    Returns:
        Dict[avito_item_id -> ClassifiedListing]
    """
    # Индекс объявлений по ID для быстрого поиска
    listings_index: Dict[str, PreparedListing] = {
        listing.avito_item_id: listing
        for listing in prepared_data.listings_for_model
    }

    classified: Dict[str, ClassifiedListing] = {}

    for result in model_response.listings:
        item_id = result.avito_item_id

        # Получаем исходные данные (если есть)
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

    # Добавляем объявления без фото как подделки (уже помечены в 2.2)
    for no_photo_id in prepared_data.listings_no_photos:
        if no_photo_id not in classified:
            # Находим оригинальные данные
            original_listing = listings_index.get(no_photo_id)
            classified[no_photo_id] = ClassifiedListing(
                avito_item_id=no_photo_id,
                is_original=False,
                is_new=False,
                reason="Нет фото — невозможно проверить подлинность",
                price=original_listing.price if original_listing else 0,
                seller_name=original_listing.seller_name if original_listing else "",
            )

    # Добавляем объявления отфильтрованные по ключевым словам как подделки
    for listing in prepared_data.keyword_rejected_listings:
        item_id = listing.avito_item_id
        if item_id not in classified:
            # Получаем причину из keyword_rejected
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
) -> Tuple[List[DuplicateGroup], Dict[str, str]]:
    """@alg: agent-1/detect-visual-duplicates

    Объединение 4 уровней дедупликации в единый граф.

    Уровни:
    1. Хеш-дубликаты (из 2.3, в dedup_map.duplicates)
    2. Визуальные дубликаты (из ответа модели, поле duplicate_of)
    3. Дубликаты по продавцу (программно: один seller + один articulum)
    4. Текстовые дубликаты (из ответа модели, включены в duplicate_of)

    Алгоритм:
    1. Инициализировать Union-Find со всеми ID
    2. Добавить связи хеш-дубликатов
    3. Добавить связи из duplicate_of (визуальные + текстовые)
    4. Добавить связи по продавцу
    5. Для каждой группы выбрать оригинал с минимальной ценой

    Валидация duplicate_of:
    - Если duplicate_of указывает на несуществующий ID — WARNING, игнорируем

    Args:
        classified: Классифицированные объявления
        prepared_data: Исходные данные с dedup_map
        model_response: Ответ модели с duplicate_of

    Returns:
        Tuple[группы дубликатов, mapping duplicate_id -> original_id]
    """
    uf = UnionFind()
    warnings: List[str] = []
    valid_ids = set(classified.keys())

    # Инициализируем все ID
    for item_id in valid_ids:
        uf.find(item_id)

    # Уровень 1: Хеш-дубликаты (из 2.3)
    for dup_id, orig_id in prepared_data.dedup_map.duplicates.items():
        if dup_id in valid_ids and orig_id in valid_ids:
            uf.union(dup_id, orig_id)

    # Уровень 2 + 4: Визуальные и текстовые дубликаты (из duplicate_of)
    for result in model_response.listings:
        if result.duplicate_of:
            item_id = result.avito_item_id
            dup_of = result.duplicate_of

            # Валидация: проверяем что duplicate_of существует
            if dup_of not in valid_ids:
                warnings.append(f"Галлюцинация: duplicate_of={dup_of} для {item_id} не существует")
                logger.warning(f"Hallucinated duplicate_of: {item_id} -> {dup_of}")
                continue

            if item_id in valid_ids:
                uf.union(item_id, dup_of)

    # Уровень 3: Дубликаты по продавцу
    # Группируем по (seller_name, articulum)
    seller_groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for item_id, cl in classified.items():
        if cl.seller_name:
            # Используем articulum из prepared_data
            articulum = prepared_data.smart_article
            key = (cl.seller_name, articulum)
            seller_groups[key].append(item_id)

    # Объединяем объявления от одного продавца
    for (seller, articulum), group_ids in seller_groups.items():
        if len(group_ids) > 1:
            # Объединяем все в одну группу
            first_id = group_ids[0]
            for other_id in group_ids[1:]:
                uf.union(first_id, other_id)

    # Получаем финальные группы
    raw_groups = uf.get_groups()

    # Формируем DuplicateGroup с выбором оригинала (минимальная цена)
    duplicate_groups: List[DuplicateGroup] = []
    original_mapping: Dict[str, str] = {}  # duplicate_id -> original_id

    for root, members in raw_groups.items():
        if len(members) == 1:
            # Нет дубликатов
            continue

        # Сортируем по цене (возрастание), при равенстве — по ID
        sorted_members = sorted(
            members,
            key=lambda x: (classified[x].price, x)
        )

        original_id = sorted_members[0]
        duplicate_ids = sorted_members[1:]

        # Определяем источник (для отладки)
        source = "mixed"  # Обычно смешанный после объединения

        duplicate_groups.append(DuplicateGroup(
            original_id=original_id,
            duplicate_ids=duplicate_ids,
            source=source,
        ))

        # Сохраняем mapping
        for dup_id in duplicate_ids:
            original_mapping[dup_id] = original_id
            # Обновляем original_id в классифицированном объявлении
            classified[dup_id].original_id = original_id

    logger.info(
        f"Dedup: {len(duplicate_groups)} групп дубликатов, "
        f"{len(original_mapping)} дубликатов -> оригиналов"
    )

    if warnings:
        logger.warning(f"Dedup warnings: {len(warnings)}")

    return duplicate_groups, original_mapping


def select_reference_photos(
    model_response: ModelResponse,
    prepared_data: PreparedData,
    classified: Dict[str, ClassifiedListing],
) -> List[bytes]:
    """@alg: agent-1/select-reference-photos

    Выбор эталонных фото из ответа модели.

    Эталонные фото используются для сравнения с eBay.
    Берутся только из оригиналов (is_original=true).

    ВАЖНО: Reference photos сохраняются в ОРИГИНАЛЬНОМ (несжатом) виде.
    Сжатие применяется ТОЛЬКО для отправки в модель (agent1-reasoning).
    Это необходимо для качественного сравнения с eBay в Agent 2.

    Валидация:
    - avito_item_id должен существовать в входных данных
    - image_order должен быть валидным
    - Объявление должно быть оригиналом

    Fallback:
    - Если reference_photos пусты или невалидны
    - Берём первое фото первого оригинала

    Args:
        model_response: Ответ модели с reference_photos
        prepared_data: Исходные данные с фото (включая original_images)
        classified: Классифицированные объявления

    Returns:
        Список бинарных данных эталонных фото (НЕСЖАТЫХ)
    """
    reference_photos: List[bytes] = []
    warnings: List[str] = []

    # Используем оригинальные (несжатые) изображения из prepared_data
    # Это гарантирует качественные reference photos для сравнения с eBay
    photo_index: Dict[Tuple[str, int], bytes] = prepared_data.original_images or {}

    # Обрабатываем reference_photos из ответа модели
    for ref in model_response.reference_photos:
        item_id = ref.avito_item_id
        image_order = ref.image_order

        # Валидация: ID существует?
        if item_id not in classified:
            warnings.append(f"reference_photo: ID {item_id} не существует")
            continue

        # Валидация: это оригинал?
        if not classified[item_id].is_original:
            warnings.append(f"reference_photo: {item_id} не оригинал")
            continue

        # Получаем фото
        key = (item_id, image_order)
        if key not in photo_index:
            warnings.append(f"reference_photo: фото {item_id}/{image_order} не найдено")
            continue

        reference_photos.append(photo_index[key])

    # Fallback: если нет валидных эталонных фото
    if not reference_photos:
        logger.warning("No valid reference_photos, using fallback")
        warnings.append("Fallback: используем первое фото первого оригинала")

        # Находим первый оригинал
        for listing in prepared_data.listings_for_model:
            item_id = listing.avito_item_id
            if item_id in classified and classified[item_id].is_original:
                if listing.images:
                    # Берём первое фото
                    key = (item_id, listing.images[0].image_order)
                    if key in photo_index:
                        reference_photos.append(photo_index[key])
                        break

    logger.info(f"Reference photos: {len(reference_photos)} фото выбрано")
    if warnings:
        logger.warning(f"Reference photos warnings: {warnings}")

    return reference_photos


def calculate_min_price(
    classified: Dict[str, ClassifiedListing],
    original_mapping: Dict[str, str],
) -> Optional[int]:
    """@alg: agent-1/calculate-min-price

    Вычисление минимальной цены среди оригиналов.

    Считаем только уникальные оригиналы (не дубликаты).
    Цена в рублях (конвертация в USD делается в storage).

    Args:
        classified: Классифицированные объявления
        original_mapping: Mapping дубликатов -> оригиналов

    Returns:
        Минимальная цена в рублях или None если нет оригиналов
    """
    min_price: Optional[int] = None

    for item_id, cl in classified.items():
        # Пропускаем не-оригиналы
        if not cl.is_original:
            continue

        # Пропускаем дубликаты (они указывают на другой оригинал)
        if item_id in original_mapping:
            continue

        # Учитываем цену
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

    Подсчёт уникальных оригиналов после дедупликации.

    avito_count: всего объявлений от парсера
    original_count: уникальных оригиналов ПОСЛЕ дедупликации

    Проверка порога:
    - Если original_count < MIN_ORIGINAL_COUNT (5)
    - Помечаем insufficient_originals = True
    - Это НЕ REJECT здесь — финальное решение в Orchestrator (5.9)

    Args:
        classified: Классифицированные объявления
        original_mapping: Mapping дубликатов -> оригиналов

    Returns:
        Tuple[avito_count, original_count, insufficient_originals]
    """
    avito_count = len(classified)
    original_count = 0

    for item_id, cl in classified.items():
        # Считаем только оригиналы
        if not cl.is_original:
            continue

        # Пропускаем дубликаты (они указывают на другой оригинал)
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
    """Полная обработка результатов классификации.

    Объединяет все шаги обработки:
    1. classify_listings
    2. detect_visual_duplicates
    3. select_reference_photos
    4. calculate_min_price
    5. count_unique_originals

    Args:
        parse_result: Результат парсинга JSON
        prepared_data: Исходные данные

    Returns:
        ProcessingResult с полными результатами
    """
    model_response = parse_result.model_response
    if model_response is None:
        raise ValueError("model_response is None")

    warnings = list(parse_result.warnings)

    # Шаг 1: Классификация
    classified = classify_listings(model_response, prepared_data)

    # Шаг 2: Объединение дубликатов
    duplicate_groups, original_mapping = detect_visual_duplicates(
        classified, prepared_data, model_response
    )

    # Шаг 3: Выбор эталонных фото
    reference_photos = select_reference_photos(
        model_response, prepared_data, classified
    )

    # Шаг 4: Минимальная цена
    min_price_rub = calculate_min_price(classified, original_mapping)

    # Шаг 5: Подсчёт оригиналов
    avito_count, original_count, insufficient = count_unique_originals(
        classified, original_mapping
    )

    # Собираем уникальные ID оригиналов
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
