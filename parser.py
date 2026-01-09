"""
Парсер JSON ответа от модели Qwen.

Валидирует JSON через Pydantic, проверяет соответствие входным данным,
обрабатывает пустые и частичные ответы.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from pydantic import ValidationError

from src.models.agent1 import ModelResponse, PreparedData

logger = logging.getLogger(__name__)


class EmptyResponseExit(Exception):
    """@alg: agent-1/exit-empty-response

    REJECT: модель вернула пустой массив listings.

    Артикул отклоняется с причиной "empty_model_response".
    """

    def __init__(self, smart_article: str):
        self.smart_article = smart_article
        super().__init__(f"Модель вернула пустой ответ для {smart_article}")


class ModelErrorExit(Exception):
    """@alg: agent-1/exit-model-error

    REJECT: невалидный JSON или ошибка валидации Pydantic.

    Артикул отклоняется с причиной "invalid_model_response".
    Raw response сохраняется для отладки.
    """

    def __init__(self, smart_article: str, error: str, raw_response: Optional[str] = None):
        self.smart_article = smart_article
        self.error = error
        self.raw_response = raw_response
        super().__init__(f"Невалидный ответ модели для {smart_article}: {error}")


@dataclass
class ParseResult:
    """Результат парсинга ответа модели."""

    success: bool
    model_response: Optional[ModelResponse] = None  # Валидированный ответ
    raw_json: Optional[Dict[str, Any]] = None  # Исходный JSON
    unprocessed_ids: List[str] = field(default_factory=list)  # ID объявлений не обработанных моделью
    warnings: List[str] = field(default_factory=list)  # Предупреждения (галлюцинации, etc.)


def parse_model_response(
    json_content: str,
    prepared_data: PreparedData,
    raw_api_response: Optional[Dict[str, Any]] = None,
) -> ParseResult:
    """@alg: agent-1/parse-model-response

    Парсинг и валидация JSON ответа от модели.

    Алгоритм:
    1. Парсинг JSON строки
    2. Валидация через Pydantic (ModelResponse)
    3. Проверка что все avito_item_id существуют во входных данных
    4. Проверка на пустой ответ (listings=[])
    5. Проверка на частичный ответ (не все объявления обработаны)

    Граничные случаи:
    - Пустой ответ → EmptyResponseExit (REJECT)
    - Невалидный JSON → ModelErrorExit (REJECT)
    - Частичный ответ → WARNING, продолжаем
    - Галлюцинация (несуществующие ID) → WARNING, игнорируем

    Args:
        json_content: JSON строка от API
        prepared_data: Входные данные для проверки ID
        raw_api_response: Полный ответ API для отладки

    Returns:
        ParseResult с валидированным ответом или ошибкой

    Raises:
        EmptyResponseExit: Если listings пустой
        ModelErrorExit: Если JSON невалиден
    """
    smart_article = prepared_data.smart_article
    warnings: List[str] = []

    # Шаг 1: Парсинг JSON
    try:
        # Логируем первые 500 символов для отладки
        logger.debug(f"Raw response preview: {json_content[:500] if json_content else 'EMPTY'}")

        # Пытаемся извлечь JSON из markdown блока если есть
        content_to_parse = json_content.strip()
        if content_to_parse.startswith("```"):
            # Извлекаем содержимое между ``` и ```
            lines = content_to_parse.split("\n")
            json_lines = []
            in_block = False
            for line in lines:
                if line.startswith("```") and not in_block:
                    in_block = True
                    continue
                elif line.startswith("```") and in_block:
                    break
                elif in_block:
                    json_lines.append(line)
            content_to_parse = "\n".join(json_lines)

        raw_json = json.loads(content_to_parse)
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {smart_article}, {e}")
        logger.error(f"Raw content (first 1000 chars): {json_content[:1000] if json_content else 'EMPTY'}")
        raise ModelErrorExit(
            smart_article=smart_article,
            error=f"JSONDecodeError: {e}",
            raw_response=json_content,
        )

    # Шаг 2: Валидация через Pydantic
    try:
        model_response = ModelResponse.model_validate(raw_json)
    except ValidationError as e:
        logger.error(f"Pydantic validation error: {smart_article}, {e}")
        raise ModelErrorExit(
            smart_article=smart_article,
            error=f"ValidationError: {e}",
            raw_response=json_content,
        )

    # Шаг 3: Проверка на пустой ответ
    if not model_response.listings:
        logger.warning(f"Empty response: {smart_article}")
        raise EmptyResponseExit(smart_article=smart_article)

    # Шаг 4: Собираем множество валидных ID из входных данных
    valid_ids: Set[str] = {
        listing.avito_item_id
        for listing in prepared_data.listings_for_model
    }

    # Шаг 5: Проверяем ID в ответе модели
    response_ids: Set[str] = set()
    hallucinated_ids: List[str] = []

    for listing_result in model_response.listings:
        item_id = listing_result.avito_item_id
        response_ids.add(item_id)

        # Проверка на галлюцинацию (несуществующий ID)
        if item_id not in valid_ids:
            hallucinated_ids.append(item_id)
            warnings.append(f"Галлюцинация: ID {item_id} не существует во входных данных")

        # Проверка duplicate_of на галлюцинацию
        if listing_result.duplicate_of and listing_result.duplicate_of not in valid_ids:
            warnings.append(
                f"Галлюцинация duplicate_of: {listing_result.duplicate_of} для {item_id}"
            )

    # Логируем галлюцинации
    if hallucinated_ids:
        logger.warning(
            f"Hallucinated IDs: {smart_article}, {len(hallucinated_ids)} IDs: {hallucinated_ids}"
        )

    # Шаг 5.5: Фильтрация галлюцинированных ID
    if hallucinated_ids:
        # Фильтруем listings — оставляем только существующие ID
        original_listings_count = len(model_response.listings)
        model_response.listings = [
            listing for listing in model_response.listings
            if listing.avito_item_id in valid_ids
        ]
        filtered_listings_count = original_listings_count - len(model_response.listings)

        # Фильтруем reference_photos аналогично
        original_refs_count = len(model_response.reference_photos)
        model_response.reference_photos = [
            ref for ref in model_response.reference_photos
            if ref.avito_item_id in valid_ids
        ]
        filtered_refs_count = original_refs_count - len(model_response.reference_photos)

        # Логируем результат фильтрации
        if filtered_listings_count > 0 or filtered_refs_count > 0:
            logger.info(
                f"Filtered hallucinations: {smart_article}, "
                f"listings: {filtered_listings_count}/{original_listings_count}, "
                f"reference_photos: {filtered_refs_count}/{original_refs_count}"
            )

        # Проверка: если ВСЕ ответы были галлюцинациями
        if not model_response.listings:
            logger.warning(f"All responses were hallucinations: {smart_article}")
            raise EmptyResponseExit(smart_article=smart_article)

        # Пересчитываем response_ids после фильтрации
        response_ids = {listing.avito_item_id for listing in model_response.listings}

    # Шаг 6: Проверяем на частичный ответ
    unprocessed_ids = list(valid_ids - response_ids)
    if unprocessed_ids:
        logger.warning(
            f"Partial response: {smart_article}, "
            f"{len(unprocessed_ids)}/{len(valid_ids)} не обработаны: {unprocessed_ids}"
        )
        warnings.append(
            f"Частичный ответ: {len(unprocessed_ids)} объявлений не обработаны моделью"
        )

    # Шаг 7: Проверяем reference_photos на валидность
    for ref_photo in model_response.reference_photos:
        if ref_photo.avito_item_id not in valid_ids:
            warnings.append(
                f"Галлюцинация reference_photo: ID {ref_photo.avito_item_id}"
            )

    logger.info(
        f"Parse success: {smart_article}, "
        f"{len(model_response.listings)} listings, "
        f"{len(model_response.reference_photos)} reference_photos, "
        f"{len(warnings)} warnings"
    )

    return ParseResult(
        success=True,
        model_response=model_response,
        raw_json=raw_json,
        unprocessed_ids=unprocessed_ids,
        warnings=warnings,
    )
