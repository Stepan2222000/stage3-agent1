"""Предварительная фильтрация объявлений по ключевым словам."""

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


NEGATION_PREFIXES: list[str] = [
    "не ",
    "это не ",
    "никакой ",
    "без ",
    "нет ",
]

NEGATION_PREFIXES_EN: list[str] = [
    "not ",
    "no ",
    "never ",
    "isn't ",
    "not a ",
]


@dataclass
class KeywordFilterResult:
    """Результат keyword-фильтрации."""
    passed: List[PreparedListing] = field(default_factory=list)
    rejected: List[PreparedListing] = field(default_factory=list)
    reasons: Dict[str, str] = field(default_factory=dict)
    keyword_stats: Dict[str, int] = field(default_factory=dict)


def _normalize_text(text: str) -> str:
    """Нормализация текста для поиска keywords."""
    if not text:
        return ""

    text = text.lower()
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"[^\w\s/]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _combine_text_fields(listing: PreparedListing) -> str:
    """Объединение всех текстовых полей объявления."""
    parts: List[str] = []

    if listing.title:
        parts.append(listing.title)

    if listing.description:
        parts.append(listing.description)

    if listing.characteristics:
        for value in listing.characteristics.values():
            if value:
                parts.append(str(value))

    return " ".join(parts)


def _prepare_keywords() -> Dict[str, Pattern[str]]:
    """Подготовка словаря keyword -> compiled regex pattern с word boundary."""
    patterns: Dict[str, Pattern[str]] = {}

    all_keywords = list(AGENT1_KEYWORDS_RU) + list(AGENT1_KEYWORDS_EN)

    for kw in all_keywords:
        normalized = _normalize_text(kw)
        if normalized:
            pattern = re.compile(
                r'\b' + re.escape(normalized) + r'\b',
                re.UNICODE | re.IGNORECASE
            )
            patterns[normalized] = pattern

    return patterns


def _is_negated(text: str, match_start: int, keyword: str) -> bool:
    """Проверка, является ли найденное слово частью негации."""
    context_start = max(0, match_start - 15)
    context = text[context_start:match_start]

    all_negations = NEGATION_PREFIXES + NEGATION_PREFIXES_EN

    for neg in all_negations:
        if context.endswith(neg):
            logger.debug(f"Negation detected: '{neg}' before '{keyword}'")
            return True

    return False


def _find_keyword(text: str, keyword_patterns: Dict[str, Pattern[str]]) -> str | None:
    """Поиск первого keyword в тексте С УЧЁТОМ НЕГАЦИЙ."""
    text_normalized = _normalize_text(text)

    for keyword, pattern in keyword_patterns.items():
        match = pattern.search(text_normalized)
        if match:
            if _is_negated(text_normalized, match.start(), keyword):
                continue
            return keyword

    return None


def filter_by_keywords(
    listings: List[PreparedListing],
    smart_article: str,
) -> KeywordFilterResult:
    """@alg: agent-1/filter-by-keywords
    Предварительная фильтрация по ключевым словам. Подделки/б/у не отправляются в модель.
    """
    result = KeywordFilterResult()

    if not AGENT1_KEYWORD_FILTER_ENABLED:
        result.passed = listings
        logger.debug(f"filter_by_keywords({smart_article}): фильтр отключён, пропуск")
        return result

    keyword_patterns = _prepare_keywords()

    if not keyword_patterns:
        result.passed = listings
        logger.warning(f"filter_by_keywords({smart_article}): пустой список keywords")
        return result

    for listing in listings:
        combined_text = _combine_text_fields(listing)
        found_keyword = _find_keyword(combined_text, keyword_patterns)

        if found_keyword:
            result.rejected.append(listing)
            result.reasons[listing.avito_item_id] = f"Keyword: {found_keyword}"
            result.keyword_stats[found_keyword] = (
                result.keyword_stats.get(found_keyword, 0) + 1
            )
            logger.debug(
                f"filter_by_keywords({smart_article}): "
                f"отфильтровано {listing.avito_item_id} — '{found_keyword}'"
            )
        else:
            result.passed.append(listing)

    if result.rejected:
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
