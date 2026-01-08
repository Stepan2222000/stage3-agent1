"""
Подготовка изображений для Agent 1.

Равномерная выборка фото из объявлений, конвертация в base64,
обработка объявлений без фото.
"""

import base64
import logging
from dataclasses import dataclass
from typing import List, Tuple

from src.config import (
    AGENT1_MAX_IMAGES_PER_CALL,
    AGENT1_MAX_IMAGES_PER_LISTING,
    AGENT1_MAX_LISTINGS_PER_CALL,
)
from src.models.agent1 import PreparedListing, ProcessedImage
from src.models.base import Listing

logger = logging.getLogger(__name__)


@dataclass
class PrepareResult:
    """Результат подготовки изображений."""

    listings_with_photos: List[PreparedListing]  # Объявления с фото (для модели)
    listings_no_photos: List[str]  # avito_item_id без фото (помечены как подделки)
    total_images: int  # Общее количество фото для модели
    is_all_no_photos: bool  # True если ВСЕ объявления без фото (EXIT)


class NoPhotosExit(Exception):
    """@alg: agent-1/exit-no-photos

    Исключение: все объявления артикула без фото.
    Артикул должен быть REJECT с причиной "no_photos".

    Граничный случай: ВСЕ объявления без фото.
    Поведение: REJECT артикул, переход к results-storage/start.
    НЕ останавливать обработку пакета — только текущий артикул.
    """

    def __init__(self, smart_article: str, listings_count: int):
        self.smart_article = smart_article
        self.listings_count = listings_count
        super().__init__(
            f"Все {listings_count} объявлений артикула {smart_article} без фото"
        )


def prepare_images(
    listings: List[Listing],
    smart_article: str,
    max_images_per_call: int = AGENT1_MAX_IMAGES_PER_CALL,
    max_listings_per_call: int = AGENT1_MAX_LISTINGS_PER_CALL,
    max_images_per_listing: int = AGENT1_MAX_IMAGES_PER_LISTING,
) -> PrepareResult:
    """@alg: agent-1/prepare-images

    Подготовка изображений для отправки в модель Qwen.

    Алгоритм равномерной выборки:
    1. Сортировка объявлений (по дате размещения если есть, иначе по ID)
    2. Первый проход: по 1 первому фото от каждого объявления
    3. Второй проход: добавить остальные фото если есть место
    4. Соблюдать лимиты MAX_IMAGES_PER_CALL, MAX_IMAGES_PER_LISTING

    Объявления без фото:
    - Помечаются как подделки (is_fake_no_photos=True)
    - Добавляется причина "невозможно проверить без фото"
    - НЕ отправляются в модель

    EXIT условие:
    - Если ВСЕ объявления без фото — NoPhotosExit
    - Артикул REJECT с причиной "no_photos"

    Args:
        listings: Список Listing от Avito Parser
        smart_article: Артикул для логирования
        max_images_per_call: Максимум фото за вызов (100)
        max_listings_per_call: Максимум объявлений за вызов (200)
        max_images_per_listing: Максимум фото от одного объявления (5)

    Returns:
        PrepareResult с подготовленными данными

    Raises:
        NoPhotosExit: Если все объявления без фото
    """
    if not listings:
        logger.warning(f"prepare_images({smart_article}): пустой список объявлений — EXIT no_photos")
        raise NoPhotosExit(smart_article, 0)

    # Шаг 1: Сортировка объявлений
    # TODO: Сортировка по дате размещения когда поле появится в модели
    # Пока сортируем по avito_item_id для стабильности результатов
    sorted_listings = sorted(listings, key=lambda x: x.avito_item_id)

    # Ограничение количества объявлений
    if len(sorted_listings) > max_listings_per_call:
        logger.info(
            f"prepare_images({smart_article}): ограничение {len(sorted_listings)} -> {max_listings_per_call} объявлений"
        )
        sorted_listings = sorted_listings[:max_listings_per_call]

    # Разделяем на объявления с фото и без
    listings_with_images: List[Listing] = []
    listings_no_photos: List[str] = []

    for listing in sorted_listings:
        if listing.images:
            listings_with_images.append(listing)
        else:
            listings_no_photos.append(listing.avito_item_id)

    # EXIT: Все объявления без фото
    if not listings_with_images:
        logger.warning(
            f"prepare_images({smart_article}): ВСЕ {len(sorted_listings)} объявлений без фото — EXIT no_photos"
        )
        raise NoPhotosExit(smart_article, len(sorted_listings))

    # Шаг 2-3: Равномерная выборка фото
    prepared_listings: List[PreparedListing] = []
    total_images = 0
    images_budget = max_images_per_call

    # Первый проход: по 1 первому фото от каждого объявления
    first_pass_images: List[Tuple[Listing, ProcessedImage]] = []

    for listing in listings_with_images:
        if images_budget <= 0:
            break

        first_image = listing.images[0]
        processed = _convert_image_to_base64(listing, first_image)
        first_pass_images.append((listing, processed))
        images_budget -= 1

    # Второй проход: добавить остальные фото если есть место
    listing_to_images: dict[str, List[ProcessedImage]] = {}

    for listing, first_processed in first_pass_images:
        listing_to_images[listing.avito_item_id] = [first_processed]

    # Добавляем остальные фото (image_order > 1)
    for listing in listings_with_images:
        if listing.avito_item_id not in listing_to_images:
            continue  # Это объявление не попало в первый проход

        current_images = listing_to_images[listing.avito_item_id]
        remaining_for_listing = max_images_per_listing - len(current_images)

        for image in listing.images[1:]:  # Пропускаем первое фото
            if images_budget <= 0:
                break
            if remaining_for_listing <= 0:
                break

            processed = _convert_image_to_base64(listing, image)
            current_images.append(processed)
            images_budget -= 1
            remaining_for_listing -= 1

        if images_budget <= 0:
            break

    # Формируем PreparedListing для каждого объявления
    for listing in listings_with_images:
        if listing.avito_item_id not in listing_to_images:
            continue

        images = listing_to_images[listing.avito_item_id]
        prepared = PreparedListing.from_listing(listing, images, is_fake=False)
        prepared_listings.append(prepared)
        total_images += len(images)

    # Создаём PreparedListing для объявлений без фото (помечены как подделки)
    listings_no_photos_prepared: List[PreparedListing] = []
    for listing in sorted_listings:
        if listing.avito_item_id in listings_no_photos:
            prepared = PreparedListing.from_listing(listing, images=[], is_fake=True)
            listings_no_photos_prepared.append(prepared)

    logger.info(
        f"prepare_images({smart_article}): "
        f"{len(prepared_listings)} объявлений с {total_images} фото, "
        f"{len(listings_no_photos)} без фото (помечены как подделки)"
    )

    return PrepareResult(
        listings_with_photos=prepared_listings,
        listings_no_photos=listings_no_photos,
        total_images=total_images,
        is_all_no_photos=False,
    )


def _convert_image_to_base64(listing: Listing, image) -> ProcessedImage:
    """Конвертация bytes в base64 для отправки в API."""
    base64_data = base64.b64encode(image.image_data).decode("utf-8")

    return ProcessedImage(
        avito_item_id=listing.avito_item_id,
        image_order=image.image_order,
        base64_data=base64_data,
        image_hash=image.image_hash,
    )
