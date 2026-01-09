"""
Предварительная фильтрация объявлений по ключевым словам.

Объявления с признаками подделки/б/у НЕ отправляются в VLM модель.
Экономия токенов + быстрый отсев очевидных случаев.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set

from src.config import (
    AGENT1_KEYWORD_FILTER_ENABLED,
    AGENT1_KEYWORDS_EN,
    AGENT1_KEYWORDS_RU,
)
from src.models.agent1 import PreparedListing

logger = logging.getLogger(__name__)


@dataclass
class KeywordFilterResult:
    """Результат keyword-фильтрации."""

    # Прошедшие фильтр (идут дальше в pipeline)
    passed: List[PreparedListing] = field(default_factory=list)

    # Отфильтрованные (сразу fake, не идут в модель)
    rejected: List[PreparedListing] = field(default_factory=list)

    # Причины для каждого rejected: avito_item_id -> "Keyword: б/у"
    reasons: Dict[str, str] = field(default_factory=dict)

    # Статистика: какие keywords сработали и сколько раз
    keyword_stats: Dict[str, int] = field(default_factory=dict)


def _normalize_text(text: str) -> str:
    """Нормализация текста для поиска keywords.

    - Приводит к lowercase
    - Удаляет спецсимволы (кроме пробелов и слешей для б/у)
    - Нормализует пробелы
    """
    if not text:
        return ""

    # Lowercase
    text = text.lower()

    # Заменяем переносы строк на пробелы
    text = text.replace("\n", " ").replace("\r", " ")

    # Оставляем только буквы, цифры, пробелы и "/" (для "б/у")
    # Используем Unicode-совместимый regex для русских букв
    text = re.sub(r"[^\w\s/]", " ", text, flags=re.UNICODE)

    # Нормализуем множественные пробелы
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _combine_text_fields(listing: PreparedListing) -> str:
    """Объединение всех текстовых полей объявления.

    Поля: title + description + values(characteristics)
    """
    parts: List[str] = []

    # Title
    if listing.title:
        parts.append(listing.title)

    # Description
    if listing.description:
        parts.append(listing.description)

    # Characteristics (только values, ключи не важны)
    if listing.characteristics:
        for value in listing.characteristics.values():
            if value:
                parts.append(str(value))

    return " ".join(parts)


def _prepare_keywords() -> Set[str]:
    """Подготовка множества нормализованных keywords для быстрого поиска."""
    keywords: Set[str] = set()

    # Русские keywords
    for kw in AGENT1_KEYWORDS_RU:
        normalized = _normalize_text(kw)
        if normalized:
            keywords.add(normalized)

    # Английские keywords
    for kw in AGENT1_KEYWORDS_EN:
        normalized = _normalize_text(kw)
        if normalized:
            keywords.add(normalized)

    return keywords


def _find_keyword(text: str, keywords: Set[str]) -> str | None:
    """Поиск первого keyword в тексте.

    Проверяет как подстроку (не целое слово).

    Returns:
        Найденный keyword или None
    """
    text_normalized = _normalize_text(text)

    for keyword in keywords:
        if keyword in text_normalized:
            return keyword

    return None


def filter_by_keywords(
    listings: List[PreparedListing],
    smart_article: str,
) -> KeywordFilterResult:
    """@alg: agent-1/filter-by-keywords

    Предварительная фильтрация объявлений по ключевым словам.

    Объявления с признаками подделки/б/у сразу помечаются как fake
    и НЕ отправляются в VLM модель (экономия токенов).

    Алгоритм:
    1. Для каждого объявления объединить текст (title + description + characteristics)
    2. Нормализовать текст (lowercase, удалить спецсимволы)
    3. Проверить наличие любого keyword из списка
    4. Если найден — добавить в rejected с причиной

    Args:
        listings: Список объявлений после prepare_images
        smart_article: Артикул для логирования

    Returns:
        KeywordFilterResult с passed/rejected объявлениями
    """
    result = KeywordFilterResult()

    # Если фильтр отключён — пропускаем все
    if not AGENT1_KEYWORD_FILTER_ENABLED:
        result.passed = listings
        logger.debug(f"filter_by_keywords({smart_article}): фильтр отключён, пропуск")
        return result

    # Подготавливаем keywords один раз
    keywords = _prepare_keywords()

    if not keywords:
        result.passed = listings
        logger.warning(f"filter_by_keywords({smart_article}): пустой список keywords")
        return result

    # Проверяем каждое объявление
    for listing in listings:
        # Объединяем текстовые поля
        combined_text = _combine_text_fields(listing)

        # Ищем keyword
        found_keyword = _find_keyword(combined_text, keywords)

        if found_keyword:
            # Нашли keyword — добавляем в rejected
            result.rejected.append(listing)
            result.reasons[listing.avito_item_id] = f"Keyword: {found_keyword}"

            # Статистика
            result.keyword_stats[found_keyword] = (
                result.keyword_stats.get(found_keyword, 0) + 1
            )

            logger.debug(
                f"filter_by_keywords({smart_article}): "
                f"отфильтровано {listing.avito_item_id} — '{found_keyword}'"
            )
        else:
            # Keyword не найден — проходит дальше
            result.passed.append(listing)

    # Логируем итог
    if result.rejected:
        # Формируем краткую статистику по keywords
        stats_str = ", ".join(
            f"{kw}({count})" for kw, count in sorted(result.keyword_stats.items())
        )
        logger.info(
            f"filter_by_keywords({smart_article}): "
            f"{len(result.rejected)} из {len(listings)} отфильтровано ({stats_str})"
        )
    else:
        logger.debug(
            f"filter_by_keywords({smart_article}): "
            f"0 из {len(listings)} отфильтровано"
        )

    return result
