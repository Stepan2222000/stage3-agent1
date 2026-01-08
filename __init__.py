"""
Agent 1 - Классификация объявлений Avito.

Модуль визуальной классификации объявлений на оригиналы и подделки
с помощью модели Qwen2.5-VL-7B.

Публичный API:
- classify_article: Точка входа для классификации артикула
- prepare_images: Подготовка изображений для модели
- deduplicate_by_hash: Хеш-дедупликация изображений
"""

from src.stages.agent1.classifier import classify_article
from src.stages.agent1.prepare import prepare_images
from src.stages.agent1.deduplication import deduplicate_by_hash

__all__ = [
    "classify_article",
    "prepare_images",
    "deduplicate_by_hash",
]
