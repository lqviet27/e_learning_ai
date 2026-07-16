from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import config

@dataclass
class OCRBox:
    
    polygon: List[List[float]]  
    text: str
    confidence: float
    low_confidence: bool = False

    @property
    def center(self) -> Tuple[float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    @property
    def center_x(self) -> float:
        return self.center[0]

    @property
    def center_y(self) -> float:
        return self.center[1]

    @property
    def height(self) -> float:
        ys = [p[1] for p in self.polygon]
        return max(ys) - min(ys)

    @property
    def width(self) -> float:
        xs = [p[0] for p in self.polygon]
        return max(xs) - min(xs)

    @property
    def min_x(self) -> float:
        return min(p[0] for p in self.polygon)

    @property
    def max_x(self) -> float:
        return max(p[0] for p in self.polygon)

    @property
    def min_y(self) -> float:
        return min(p[1] for p in self.polygon)

    @property
    def max_y(self) -> float:
        return max(p[1] for p in self.polygon)

    def to_dict(self) -> dict:
        return {
            "polygon": self.polygon,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "low_confidence": self.low_confidence,
        }

@dataclass
class TextLine:
    
    boxes: List[OCRBox] = field(default_factory=list)

    @property
    def text(self) -> str:
                return " ".join(box.text for box in self.boxes)

    @property
    def avg_confidence(self) -> float:
        if not self.boxes:
            return 0.0
        return sum(b.confidence for b in self.boxes) / len(self.boxes)

    @property
    def has_low_confidence(self) -> bool:
        return any(b.low_confidence for b in self.boxes)

    @property
    def center_y(self) -> float:
        if not self.boxes:
            return 0.0
        return sum(b.center_y for b in self.boxes) / len(self.boxes)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "avg_confidence": round(self.avg_confidence, 4),
            "has_low_confidence": self.has_low_confidence,
            "boxes": [b.to_dict() for b in self.boxes],
        }

def _cluster_into_lines(
    boxes: List[OCRBox],
    y_threshold_ratio: float = config.LINE_MERGE_Y_THRESHOLD,
) -> List[TextLine]:
    if not boxes:
        return []

    sorted_boxes = sorted(boxes, key=lambda b: b.center_y)

    avg_height = sum(b.height for b in sorted_boxes) / len(sorted_boxes)
    y_threshold = y_threshold_ratio * avg_height

    lines: List[TextLine] = []
    current_line = TextLine(boxes=[sorted_boxes[0]])

    for box in sorted_boxes[1:]:
        if abs(box.center_y - current_line.center_y) <= y_threshold:
            current_line.boxes.append(box)
        else:
            current_line.boxes.sort(key=lambda b: b.center_x)
            lines.append(current_line)
            current_line = TextLine(boxes=[box])

    current_line.boxes.sort(key=lambda b: b.center_x)
    lines.append(current_line)

    return lines

def sort_reading_order(boxes: List[OCRBox]) -> List[TextLine]:
    if not boxes:
        return []

    lines = _cluster_into_lines(boxes)

    lines.sort(key=lambda line: line.center_y)

    return lines

def boxes_to_plain_text(lines: List[TextLine], separator: str = "\n") -> str:
    
    return separator.join(line.text for line in lines)
