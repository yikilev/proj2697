"""Выделение ключевых слов из аннотации ВКР."""

import re


KEYWORD_MARKER = re.compile(r"\b(?:ключевые\s+слова|key\s*words)\s*[:–—-]", re.I)
KEYWORD_END = re.compile(
    r"\.(?=[ \t]*(?:\n|$))"
    r"|\n(?=[ \t]*(?:Актуальность|Объект|Цель|Методы|Результаты|Об[ъь]?[её]м|"
    r"Данная работа|Выпускная квалификационная работа)\b)",
    re.I,
)


def split_annotation(annotation: str) -> tuple[str, list[str]]:
    text = annotation.replace("\r\n", "\n").replace("\r", "\n")
    # Мягкий перенос явно обозначает разрыв слова; обычный дефис неоднозначен.
    text = re.sub(r"\u00ad\s*\n\s*", "", text).replace("\u00ad", "")
    match = KEYWORD_MARKER.search(text)
    keywords = []
    if match:
        tail = text[match.end():]
        boundary = KEYWORD_END.search(tail)
        end = boundary.start() if boundary else len(tail)
        for item in re.split(r"[,;]", tail[:end]):
            keyword = " ".join(item.split()).strip(" .")
            if keyword and keyword.casefold() not in {word.casefold() for word in keywords}:
                keywords.append(keyword)
        remaining = tail[boundary.end():] if boundary else ""
        text = text[:match.start()] + "\n" + remaining
    return " ".join(text.split()), keywords
