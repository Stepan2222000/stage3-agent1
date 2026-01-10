"""Формирование промпта для модели Qwen2.5-VL-7B."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List

from src.config import (
    AGENT1_MAX_REFERENCE_PHOTOS,
    AGENT1_MIN_ORIGINAL_COUNT,
    AGENT1_MIN_REFERENCE_PHOTOS,
    OEM_BRANDS,
)
from src.models.agent1 import PreparedData

logger = logging.getLogger(__name__)


@dataclass
class PromptMessages:
    """Готовые messages для API."""
    system_message: Dict[str, str]
    user_message: Dict[str, Any]

    def to_messages_list(self) -> List[Dict[str, Any]]:
        return [self.system_message, self.user_message]


def _build_classification_criteria() -> str:
    """@alg: agent1-reasoning/classification-criteria"""
    # Формируем отсортированный список OEM брендов из конфига
    brands_list = ", ".join(sorted(OEM_BRANDS))

    return f"""
## Критерии классификации

### ОРИГИНАЛ (is_original: true) — ВСЕ условия:
1. Упаковка/маркировка OEM-производителя (см. список ниже)
2. Признаки оригинала (качество, маркировка на детали)
3. НОВОЕ состояние (не б/у, не refurbished)

### Валидные OEM бренды:
{brands_list}

### ПОДДЕЛКА (is_original: false) — ЛЮБОЙ признак:
- Маркетинговое фото (белый фон, рекламный текст, водяные знаки)
- Б/У / Refurbished / Восстановленное
- Aftermarket бренд (НЕ из списка выше)
- Безымянная коробка без маркировки
- Дефекты: сколы, царапины, размытая маркировка

### Особые правила:
- Без коробки → анализируй название, описание, маркировку на детали
- При сомнениях → ПОДДЕЛКА (консервативно)
- Только бинарный ответ true/false

### ОПРЕДЕЛЕНИЕ НОВОГО vs Б/У (is_new):

**⚠️ КРИТИЧЕСКИ ВАЖНО: По умолчанию деталь считается НОВОЙ (is_new: true)!**

**is_new: false ТОЛЬКО при наличии ОДНОГО из условий:**

1. **ЯВНЫЕ физические дефекты на фото** (должны быть ОЧЕВИДНО видны):
   - Глубокие царапины от использования
   - Грязь, масло, копоть, нагар
   - Ржавчина, сильное окисление
   - Стёртая/нечитаемая маркировка от износа
   - Явная коррозия контактов
   - Деформации от эксплуатации

2. **ЯВНОЕ указание в тексте** что это б/у:
   - В характеристиках написано "Б/у", "Состояние: Б/У"
   - В описании явно указано "б/у", "бу", "б.у.", "used"
   - Написано "снято с авто", "разборка", "контрактный"

**is_new: true (НОВАЯ деталь) — ВО ВСЕХ ОСТАЛЬНЫХ СЛУЧАЯХ:**
- Если на фото НЕТ явных дефектов → НОВАЯ
- Если в описании/характеристиках написано "Новое", "Новый" → НОВАЯ
- Если просто чистая деталь без упаковки → НОВАЯ
- Если нет информации о состоянии → НОВАЯ (по умолчанию)

**НЕ являются признаками б/у (ИГНОРИРУЙ):**
- Фото без упаковки/коробки
- Фото на столе, полу, ковре
- Отсутствие заводской плёнки
- Мелкие потёртости на упаковке (не на детали!)
- Несколько фото с разных ракурсов
- Пыль на фоне (не на детали)

**ПРАВИЛО: Сомневаешься → is_new: true (НЕ консервативно для is_new!)**
"""


def _build_visual_dedup_criteria() -> str:
    """@alg: agent1-reasoning/visual-dedup-criteria"""
    return """
## Критерии дедупликации

### Визуальная (уровень 2):
- Похожие фото → дубликаты
- Один товар с разных ракурсов → дубликат

### Текстовая (уровень 4):
- Копипаст описания → дубликат
- Похожие фото + похожее описание → дубликаты

### Формат:
- duplicate_of = avito_item_id оригинала (с мин. ценой)
- null если не дубликат
"""


def _build_reference_photo_criteria() -> str:
    """@alg: agent1-reasoning/reference-photo-criteria"""
    return f"""
## Эталонные фото

### ВАЖНО: Минимальный порог = {AGENT1_MIN_ORIGINAL_COUNT} уникальных оригиналов

После классификации ПОСЧИТАЙ уникальных оригиналов:
- is_original = true
- duplicate_of = null (не дубликат)

**Если уникальных оригиналов < {AGENT1_MIN_ORIGINAL_COUNT}:**
→ reference_photos = [] (пустой массив)
→ НЕ трать время на выбор фото
→ Артикул всё равно будет отклонён

**Если уникальных оригиналов >= {AGENT1_MIN_ORIGINAL_COUNT}:**
→ Выбери {AGENT1_MIN_REFERENCE_PHOTOS}-{AGENT1_MAX_REFERENCE_PHOTOS} лучших фото
→ ТОЛЬКО из оригиналов (is_original: true)

### Критерии качества фото:
1. Видно конструктив детали (не только коробка)
2. Резкость, хорошее освещение
3. Фото детали > фото коробки
4. Разные ракурсы

### Формат:
- {{"avito_item_id": "...", "image_order": N}}
- image_order начинается с 1
"""


def build_system_prompt() -> str:
    """@alg: agent1-reasoning/start"""
    classification = _build_classification_criteria()
    dedup = _build_visual_dedup_criteria()
    reference = _build_reference_photo_criteria()

    json_schema = """
## Формат ответа (JSON)

```json
{
  "listings": [
    {
      "avito_item_id": "123456789",
      "is_original": true,
      "is_new": true,
      "reason": "OEM упаковка Denso, заводская маркировка, новое",
      "duplicate_of": null
    }
  ],
  "reference_photos": [
    {"avito_item_id": "123456789", "image_order": 1}
  ]
}
```

### listings:
- avito_item_id — ID объявления
- is_original — true=OEM, false=подделка/aftermarket
- is_new — true=новый, false=б/у
- reason — обоснование (русский)
- duplicate_of — avito_item_id оригинала или null

### reference_photos:
- avito_item_id — источник фото
- image_order — номер фото (1, 2, 3...)
"""

    return f"""Ты — эксперт по классификации запчастей. Задача — проанализировать объявления Avito:

1. Оригинал (OEM) или подделка/aftermarket
2. Новый или б/у
3. Дубликат другого объявления
4. Выбрать эталонные фото
{classification}
{dedup}
{reference}
{json_schema}

**КРИТИЧЕСКИ ВАЖНО:**
- Твой ответ ДОЛЖЕН быть ТОЛЬКО валидным JSON объектом
- НЕ добавляй текст до или после JSON
- НЕ используй markdown блоки ```json
- Начни ответ с символа {{ и закончи символом }}
- Язык поля reason: русский
"""


def build_user_prompt(prepared_data: PreparedData) -> List[Dict[str, Any]]:
    """@alg: agent1-reasoning/exit-prompt-ready"""
    content: List[Dict[str, Any]] = []

    intro = f"""Проанализируй {len(prepared_data.listings_for_model)} объявлений.
Артикул: {prepared_data.smart_article}

---
"""
    content.append({"type": "text", "text": intro})

    for idx, listing in enumerate(prepared_data.listings_for_model, 1):
        desc = listing.description[:500] + '...' if len(listing.description) > 500 else listing.description

        chars_text = ""
        if listing.characteristics:
            chars = listing.characteristics
            if isinstance(chars, str):
                import json
                try:
                    chars = json.loads(chars)
                except json.JSONDecodeError:
                    chars = {}
            if isinstance(chars, dict) and chars:
                chars_lines = [f"  - {k}: {v}" for k, v in chars.items()]
                chars_text = "\n- Характеристики:\n" + "\n".join(chars_lines)

        text = f"""
### Объявление {idx}
- avito_item_id: {listing.avito_item_id}
- Название: {listing.title}
- Описание: {desc}
- Цена: {listing.price} руб
- Продавец: {listing.seller_name}{chars_text}
"""
        content.append({"type": "text", "text": text})

        for img in listing.images:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img.base64_data}",
                    "detail": "low"
                }
            })

        if idx < len(prepared_data.listings_for_model):
            content.append({"type": "text", "text": "\n---\n"})

    logger.info(f"User prompt: {len(prepared_data.listings_for_model)} объявлений, {prepared_data.total_images} фото")
    return content


def build_prompt(prepared_data: PreparedData) -> PromptMessages:
    """Формирование полного промпта для модели."""
    system_content = build_system_prompt()
    user_content = build_user_prompt(prepared_data)

    logger.info(f"Промпт готов: {prepared_data.smart_article}")

    return PromptMessages(
        system_message={"role": "system", "content": system_content},
        user_message={"role": "user", "content": user_content},
    )
