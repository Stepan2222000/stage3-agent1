"""
Предварительная фильтрация объявлений по ключевым словам.

Объявления с признаками подделки/б/у НЕ отправляются в VLM модель.
Экономия токенов + быстрый отсев очевидных случаев.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern

from src.config import (
    AGENT1_KEYWORD_FILTER_ENABLED,
    AGENT1_KEYWORDS_EN,
    AGENT1_KEYWORDS_RU,
)
from src.models.agent1 import PreparedListing

logger = logging.getLogger(__name__)


# =============================================================================
# Паттерны негации — НЕ должны вызывать фильтрацию
# =============================================================================
# Когда продавец пишет "не китай", "это не б/у" — это признак ОРИГИНАЛА,
# а не подделки. Нужно пропускать такие объявления.

NEGATION_PREFIXES: list[str] = [
    "не ",        # "не китай", "не б/у"
    "это не ",    # "это не копия"
    "никакой ",   # "никакой китай"
    "без ",       # редко, но "без дефектов" — ок
    "нет ",       # "нет дефектов"
]

# Дополнительные паттерны для английского
NEGATION_PREFIXES_EN: list[str] = [
    "not ",       # "not china", "not used"
    "no ",        # "no defect"
    "never ",     # "never used"
    "isn't ",     # "isn't fake"
    "not a ",     # "not a replica"
]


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


def _prepare_keywords() -> Dict[str, Pattern[str]]:
    """Подготовка словаря keyword -> compiled regex pattern.

    Используем word boundary (\b) для поиска ЦЕЛЫХ слов, а не подстрок.
    Это предотвращает ложные срабатывания:
    - "бу" не найдётся в "будет", "любую", "свободный"
    - "used" не найдётся в "reused", "unused", "caused"

    Паттерны прекомпилированы для производительности.
    """
    patterns: Dict[str, Pattern[str]] = {}

    all_keywords = list(AGENT1_KEYWORDS_RU) + list(AGENT1_KEYWORDS_EN)

    for kw in all_keywords:
        normalized = _normalize_text(kw)
        if normalized:
            # Word boundary для поиска целых слов
            # re.UNICODE обеспечивает корректную работу \b с кириллицей
            pattern = re.compile(
                r'\b' + re.escape(normalized) + r'\b',
                re.UNICODE | re.IGNORECASE
            )
            patterns[normalized] = pattern

    return patterns


def _is_negated(text: str, match_start: int, keyword: str) -> bool:
    """Проверка, является ли найденное слово частью негации.

    Смотрим N символов ДО найденного keyword.
    Если перед ним стоит "не ", "это не " и т.д. — это негация.

    Args:
        text: Нормализованный текст (lowercase)
        match_start: Позиция начала найденного keyword
        keyword: Найденное keyword (для логирования)

    Returns:
        True если это негация (НЕ нужно фильтровать)
    """
    # Берём контекст: 15 символов до keyword (достаточно для "никакой ")
    context_start = max(0, match_start - 15)
    context = text[context_start:match_start]

    # Проверяем все паттерны негации (русские и английские)
    all_negations = NEGATION_PREFIXES + NEGATION_PREFIXES_EN

    for neg in all_negations:
        if context.endswith(neg):
            logger.debug(f"Negation detected: '{neg}' before '{keyword}'")
            return True

    return False


def _find_keyword(text: str, keyword_patterns: Dict[str, Pattern[str]]) -> str | None:
    """Поиск первого keyword в тексте С УЧЁТОМ НЕГАЦИЙ.

    Проверяет как ЦЕЛОЕ СЛОВО (word boundary), а не подстроку.
    ВАЖНО: Пропускает keywords если перед ними стоит негация ("не ", "это не " и т.д.)

    Примеры:
    - "б/у" найдётся в "это б/у товар" ✓
    - "бу" НЕ найдётся в "будет в наличии" ✓ (нет ложного срабатывания)
    - "китай" НЕ найдётся в "не китай" ✓ (негация!)
    - "used" НЕ найдётся в "never used" ✓ (негация!)
    - "китай" НАЙДЁТСЯ в "китайский аналог" ✓

    Returns:
        Найденный keyword или None
    """
    text_normalized = _normalize_text(text)

    for keyword, pattern in keyword_patterns.items():
        match = pattern.search(text_normalized)
        if match:
            # Проверяем, не является ли это негацией
            if _is_negated(text_normalized, match.start(), keyword):
                # Это негация — продолжаем искать другие keywords
                continue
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

    # Подготавливаем keyword patterns один раз (прекомпилированные regex)
    keyword_patterns = _prepare_keywords()

    if not keyword_patterns:
        result.passed = listings
        logger.warning(f"filter_by_keywords({smart_article}): пустой список keywords")
        return result

    # Проверяем каждое объявление
    for listing in listings:
        # Объединяем текстовые поля
        combined_text = _combine_text_fields(listing)

        # Ищем keyword (word boundary, не substring!)
        found_keyword = _find_keyword(combined_text, keyword_patterns)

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
