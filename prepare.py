"""Подготовка изображений для Agent 1."""

import base64
import io
import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

from PIL import Image as PILImage

from src.config import (
    AGENT1_IMAGE_MAX_SIZE,
    AGENT1_IMAGE_QUALITY,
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
    listings_with_photos: List[PreparedListing]
    listings_no_photos: List[str]
    total_images: int
    is_all_no_photos: bool
    original_images: Dict[Tuple[str, int], bytes] = None  # type: ignore


class NoPhotosExit(Exception):
    """@alg: agent-1/exit-no-photos
    REJECT: все объявления артикула без фото.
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
    Подготовка изображений для модели. Равномерная выборка + сжатие.
    """
    if not listings:
        logger.warning(f"prepare_images({smart_article}): пустой список объявлений — EXIT no_photos")
        raise NoPhotosExit(smart_article, 0)

    sorted_listings = sorted(listings, key=lambda x: x.avito_item_id)

    if len(sorted_listings) > max_listings_per_call:
        logger.info(
            f"prepare_images({smart_article}): ограничение {len(sorted_listings)} -> {max_listings_per_call} объявлений"
        )
        sorted_listings = sorted_listings[:max_listings_per_call]

    listings_with_images: List[Listing] = []
    listings_no_photos: List[str] = []

    for listing in sorted_listings:
        if listing.images:
            listings_with_images.append(listing)
        else:
            listings_no_photos.append(listing.avito_item_id)

    if not listings_with_images:
        logger.warning(
            f"prepare_images({smart_article}): ВСЕ {len(sorted_listings)} объявлений без фото — EXIT no_photos"
        )
        raise NoPhotosExit(smart_article, len(sorted_listings))

    prepared_listings: List[PreparedListing] = []
    total_images = 0
    images_budget = max_images_per_call
    original_images: Dict[Tuple[str, int], bytes] = {}

    first_pass_images: List[Tuple[Listing, ProcessedImage]] = []

    for listing in listings_with_images:
        if images_budget <= 0:
            break

        first_image = listing.images[0]
        processed = _convert_image_to_base64(listing, first_image)
        first_pass_images.append((listing, processed))
        original_images[(listing.avito_item_id, first_image.image_order)] = first_image.image_data
        images_budget -= 1

    listing_to_images: dict[str, List[ProcessedImage]] = {}

    for listing, first_processed in first_pass_images:
        listing_to_images[listing.avito_item_id] = [first_processed]

    for listing in listings_with_images:
        if listing.avito_item_id not in listing_to_images:
            continue

        current_images = listing_to_images[listing.avito_item_id]
        remaining_for_listing = max_images_per_listing - len(current_images)

        for image in listing.images[1:]:
            if images_budget <= 0:
                break
            if remaining_for_listing <= 0:
                break

            processed = _convert_image_to_base64(listing, image)
            current_images.append(processed)
            original_images[(listing.avito_item_id, image.image_order)] = image.image_data
            images_budget -= 1
            remaining_for_listing -= 1

        if images_budget <= 0:
            break

    for listing in listings_with_images:
        if listing.avito_item_id not in listing_to_images:
            continue

        images = listing_to_images[listing.avito_item_id]
        prepared = PreparedListing.from_listing(listing, images, is_fake=False)
        prepared_listings.append(prepared)
        total_images += len(images)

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
        original_images=original_images,
    )


def _compress_image(
    image_data: bytes,
    max_size: int = AGENT1_IMAGE_MAX_SIZE,
    quality: int = AGENT1_IMAGE_QUALITY,
) -> bytes:
    """@alg: agent-1/compress-images
    Сжатие изображения до заданного размера с конвертацией в JPEG.
    """
    try:
        img = PILImage.open(io.BytesIO(image_data))
        width, height = img.size
        original_size = len(image_data)

        if width <= max_size and height <= max_size:
            pass
        else:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))

            img = img.resize((new_width, new_height), PILImage.Resampling.LANCZOS)

        if img.mode in ("RGBA", "P", "LA"):
            background = PILImage.new("RGB", img.size, (255, 255, 255))
            if img.mode == "P":
                img = img.convert("RGBA")
            background.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")

        output = io.BytesIO()
        img.save(output, format="JPEG", quality=quality, optimize=True)
        compressed_data = output.getvalue()

        new_size = len(compressed_data)
        if original_size > 10000:
            ratio = (1 - new_size / original_size) * 100
            logger.debug(
                f"Image compressed: {original_size} -> {new_size} bytes "
                f"({ratio:.1f}% reduction), {img.size[0]}x{img.size[1]}px"
            )

        return compressed_data

    except Exception as e:
        logger.warning(f"Image compression failed: {e}, using original")
        return image_data


def _convert_image_to_base64(listing: Listing, image) -> ProcessedImage:
    """Конвертация bytes в base64 для отправки в API."""
    compressed_data = _compress_image(image.image_data)
    base64_data = base64.b64encode(compressed_data).decode("utf-8")

    return ProcessedImage(
        avito_item_id=listing.avito_item_id,
        image_order=image.image_order,
        base64_data=base64_data,
        image_hash=image.image_hash,
    )
