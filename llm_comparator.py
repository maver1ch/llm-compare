#!/usr/bin/env python3
"""
LLM Comparator Module (Gemini 2.0 Flash)

Compares OCR results (OpenAI vs. Gemini) using Gemini 2.0 Flash to
identify mathematical content differences, supports teacher choices,
and builds a merged final output. Also assesses low-confidence cases.
"""

from __future__ import annotations

import json
import asyncio
from typing import Dict, List, Optional, Any, Tuple
import logging

from google import genai
from config import GEMINI_API_KEY


def _is_math_content(text: str) -> bool:
    """Return True if text likely contains mathematical content."""
    if not text:
        return False
    t = text.strip()
    if not t:
        return False
    # Heuristics: digits with math separators/operators or LaTeX/math markers
    math_markers = ["+", "-", "=", "×", "÷", "/", "\\frac", "^", "$", "\\sum", "\\int", "%"]
    if any(m in t for m in math_markers):
        return True
    # Many digits or list-like numbers imply math context
    digits = sum(ch.isdigit() for ch in t)
    return digits >= 3


def _estimate_item_count(text: str) -> int:
    """Estimate number of list items/segments in OCR text."""
    if not text:
        return 0
    seps = ["\n", ";", "•", "- ", ") ", ")", "-", "–"]
    counts = [text.count(s) for s in seps]
    base = max(counts) if counts else 0
    # At least 1 when there is content
    return max(1, base + 1) if text.strip() else 0


class LLMComparator:
    """Comparator using Gemini 2.0 Flash to extract math differences.

    Output format: a JSON array of objects with keys
    {"openai": str, "gemini": str, "description": str}.
    Empty-string values represent missing segments on that side.
    """

    def __init__(self) -> None:
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = "gemini-2.0-flash"

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def _create_comparison_prompt(self, openai_result: str, gemini_result: str) -> str:
        """Create the Vietnamese prompt for Gemini to list differences as an array."""
        return f"""
Bạn là trợ lý so sánh kết quả OCR cho nội dung toán học.
Mục tiêu: CHỈ ra những KHÁC BIỆT về NỘI DUNG TOÁN HỌC giữa hai văn bản (OpenAI vs Gemini).

Quy tắc:
- Bỏ qua khác biệt định dạng (markdown, backticks, khoảng trắng, xuống dòng, ký tự gạch đầu dòng) nếu KHÔNG làm đổi nội dung toán học.
- Xử lý cả trường hợp THÊM/THIẾU mục/hạng so với bên kia:
  • Nếu chỉ OpenAI có mục đó → đặt "gemini" = "" (chuỗi rỗng).
  • Nếu chỉ Gemini có mục đó → đặt "openai" = "" (chuỗi rỗng).
- Với khác biệt thay thế tại cùng vị trí, chỉ nêu đúng đoạn con khác nhau của mỗi bên.
- Không suy luận vượt quá văn bản; chỉ dựa vào chuỗi đầu vào.

Đầu vào
[OPENAI]
{openai_result}

[GEMINI]
{gemini_result}

Đầu ra BẮT BUỘC: TRẢ VỀ MỘT MẢNG JSON, mỗi phần tử có 3 khóa:
{{
  "openai": "<đoạn khác biệt từ OpenAI hoặc \"\">",
  "gemini": "<đoạn khác biệt từ Gemini hoặc \"\">",
  "description": "<mô tả ngắn gọn khác biệt>"
}}
Yêu cầu:
- Chỉ trả về MẢNG JSON (không có giải thích/markdown).
- Nếu không có khác biệt nội dung toán học, trả về mảng rỗng: [].
"""

    def compare_ocr_results_sync(self, openai_result: str, gemini_result: str) -> List[Dict[str, str]]:
        """Synchronously call Gemini 2.0 Flash to obtain differences as a list."""
        try:
            prompt = self._create_comparison_prompt(openai_result, gemini_result)
            self.logger.info("Calling Gemini 2.0 Flash for comparison…")
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                # Keep deterministic and concise
                config={"temperature": 0.0, "max_output_tokens": 1024},
            )
            content = (getattr(response, "text", None) or "").strip()

            def _strip_fences(t: str) -> str:
                t = t.strip()
                if t.startswith("```"):
                    # remove first line (``` or ```json)
                    lines = t.splitlines()
                    # find closing fence
                    try:
                        end_idx = next(i for i, ln in enumerate(lines[1:], start=1) if ln.strip().startswith("```"))
                    except StopIteration:
                        end_idx = len(lines)
                    body = "\n".join(lines[1:end_idx])
                    return body.strip()
                return t

            def _extract_json_array_str(t: str) -> Optional[str]:
                s = _strip_fences(t)
                # fast path
                if s.startswith("[") and s.endswith("]"):
                    return s
                # find first '[' and matching ']'
                start = s.find("[")
                if start == -1:
                    return None
                depth = 0
                for i in range(start, len(s)):
                    ch = s[i]
                    if ch == '[':
                        depth += 1
                    elif ch == ']':
                        depth -= 1
                        if depth == 0:
                            return s[start:i+1]
                return None

            def _coerce_list(obj: Any) -> List[Dict[str, str]]:
                if isinstance(obj, list):
                    out: List[Dict[str, str]] = []
                    for item in obj:
                        if isinstance(item, dict):
                            out.append({
                                "openai": str(item.get("openai", "")),
                                "gemini": str(item.get("gemini", "")),
                                "description": str(item.get("description", "")),
                            })
                    return out
                if isinstance(obj, dict):
                    # legacy map → list
                    return [{
                        "openai": str(v.get("openai", "")),
                        "gemini": str(v.get("gemini", "")),
                        "description": str(v.get("description", "")),
                    } for _, v in sorted(obj.items()) if isinstance(v, dict)]
                return []

            arr_text = _extract_json_array_str(content) or content
            differences_obj = json.loads(arr_text)
            out = _coerce_list(differences_obj)
            self.logger.info("Found %d differences", len(out))
            return out
        except Exception as e:
            self.logger.error("Comparison failed: %s", e)
            # Return empty list on failure so callers can handle gracefully
            return []

    async def compare_ocr_results(self, openai_result: str, gemini_result: str) -> List[Dict[str, str]]:
        """Async wrapper around the synchronous comparison for compatibility."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.compare_ocr_results_sync, openai_result, gemini_result)


class ComparisonResult:
    """Store/manage comparison results, choices, and build final output.

    - differences: list of {openai, gemini, description}
    - edited_differences: same structure, user-edited
    - choices: per-difference selection of source: openai|gemini|custom
    - final_result: merged string (None if non-math/empty case)
    - low_confidence: flag for too many logical mismatches
    - confidence_reason: short message
    - base_preference: default base for merging ("gemini")
    """

    def __init__(self, image_name: str, openai_result: str, gemini_result: str) -> None:
        self.image_name: str = image_name
        self.openai_result: str = openai_result
        self.gemini_result: str = gemini_result

        self.differences: List[Dict[str, str]] = []
        self.edited_differences: List[Dict[str, str]] = []
        self.choices: List[Dict[str, str]] = []

        self.final_result: Optional[str] = None
        self.is_reviewed: bool = False

        self.low_confidence: bool = False
        self.confidence_reason: str = ""
        self.base_preference: str = "gemini"

    def set_differences(self, differences: List[Dict[str, str]]) -> None:
        """Set LLM differences and initialize edited versions and choices."""
        self.differences = differences or []
        # Deep copy simple dicts
        self.edited_differences = [
            {"openai": d.get("openai", ""), "gemini": d.get("gemini", ""), "description": d.get("description", "")}  # type: ignore
            for d in self.differences
        ]
        # Default selection: base preference (gemini)
        self.choices = [
            {"selection": "gemini", "custom_value": ""} for _ in self.differences
        ]

    def update_difference(self, index: int, edited_content: Dict[str, str]) -> None:
        """Update a specific difference after editing by index."""
        if 0 <= index < len(self.edited_differences):
            self.edited_differences[index].update(edited_content)

    def set_choice(self, index: int, selection: str, custom_value: str = "") -> None:
        """Set teacher choice for a difference."""
        if 0 <= index < len(self.choices):
            self.choices[index] = {"selection": selection, "custom_value": custom_value}

    def _assess_confidence(self) -> Tuple[bool, str]:
        """Assess low-confidence scenarios and return (low_confidence, reason)."""
        # Non-math or empty on both sides → final output should be None
        math_left = _is_math_content(self.openai_result)
        math_right = _is_math_content(self.gemini_result)
        if not math_left and not math_right:
            return True, "Non-math or empty content on both sides"

        # Too many differences vs estimated items → low confidence
        diff_count = len(self.differences)
        total_items = max(_estimate_item_count(self.openai_result), _estimate_item_count(self.gemini_result))
        if total_items == 0 and diff_count > 0:
            return True, "Differences exist but no identifiable item structure"
        if total_items > 0:
            ratio = diff_count / max(1, total_items)
            if diff_count >= 6 or ratio >= 0.6:
                return True, f"High mismatch: {diff_count} diffs over ~{total_items} items"
        return False, ""

    def apply_choices(self, base: Optional[str] = None) -> Optional[str]:
        """Build final merged output from choices; returns None if should null out.

        - If both inputs are empty/non-math, returns None and flags low_confidence.
        - Uses base text (default Gemini) and applies per-difference operations.
        """
        base_pref = (base or self.base_preference or "gemini").lower()
        base_text = self.gemini_result if base_pref == "gemini" else self.openai_result

        # Confidence / null-out check
        lc, reason = self._assess_confidence()
        self.low_confidence = lc
        self.confidence_reason = reason
        if lc and (not _is_math_content(self.openai_result) and not _is_math_content(self.gemini_result)):
            self.final_result = None
            return None

        text = base_text or ""

        def replace_first(haystack: str, needle: str, repl: str) -> str:
            if not needle:
                return haystack
            idx = haystack.find(needle)
            if idx == -1:
                return haystack
            return haystack[:idx] + repl + haystack[idx + len(needle):]

        def append_segment(haystack: str, seg: str) -> str:
            if not seg:
                return haystack
            # Prefer semicolon-separated lists
            if ";" in haystack:
                sep = "; " if not haystack.rstrip().endswith(";") else " "
                return haystack.rstrip() + sep + seg
            # Else, append on new line
            nl = "\n" if not haystack.endswith("\n") else ""
            return haystack + nl + seg

        # Ensure choices list aligns
        if len(self.choices) != len(self.edited_differences):
            self.choices = self.choices[:len(self.edited_differences)] + [
                {"selection": "gemini", "custom_value": ""}
            ] * max(0, len(self.edited_differences) - len(self.choices))

        for i, diff in enumerate(self.edited_differences):
            choice = self.choices[i] if i < len(self.choices) else {"selection": "gemini", "custom_value": ""}
            sel = (choice.get("selection") or "gemini").lower()
            custom_val = choice.get("custom_value", "")
            o_seg = diff.get("openai", "")
            g_seg = diff.get("gemini", "")

            # Determine chosen text
            chosen = custom_val if sel == "custom" else (g_seg if sel == "gemini" else o_seg)

            if base_pref == "gemini":
                # Replace Gemini segment with chosen, or add/remove
                if g_seg and o_seg:
                    text = replace_first(text, g_seg, chosen)
                elif g_seg and not o_seg:
                    # deletion from base (Gemini had extra)
                    if sel in ("openai", "custom") and not chosen:
                        text = replace_first(text, g_seg, "")
                    elif sel in ("openai", "custom") and chosen:
                        text = replace_first(text, g_seg, chosen)
                elif o_seg and not g_seg:
                    # addition into base (Gemini missing)
                    text = append_segment(text, chosen)
                # else both empty: ignore here (handled by confidence/null logic)
            else:
                # Base = OpenAI
                if o_seg and g_seg:
                    text = replace_first(text, o_seg, chosen)
                elif o_seg and not g_seg:
                    if sel in ("gemini", "custom") and not chosen:
                        text = replace_first(text, o_seg, "")
                    elif sel in ("gemini", "custom") and chosen:
                        text = replace_first(text, o_seg, chosen)
                elif g_seg and not o_seg:
                    text = append_segment(text, chosen)

        self.final_result = text
        return self.final_result

    def mark_as_reviewed(self) -> None:
        """Mark the comparison as reviewed by a teacher."""
        self.is_reviewed = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "image_name": self.image_name,
            "openai_result": self.openai_result,
            "gemini_result": self.gemini_result,
            "differences": self.differences,
            "edited_differences": self.edited_differences,
            "choices": self.choices,
            "final_result": self.final_result,
            "is_reviewed": self.is_reviewed,
            "low_confidence": self.low_confidence,
            "confidence_reason": self.confidence_reason,
            "base_preference": self.base_preference,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComparisonResult":
        """Create ComparisonResult from dictionary."""
        result = cls(data["image_name"], data["openai_result"], data["gemini_result"])
        # Handle both legacy dict and new list format
        diffs = data.get("differences", [])
        if isinstance(diffs, dict):
            # Legacy: convert dict of parts to list
            diffs = [
                {"openai": v.get("openai", ""), "gemini": v.get("gemini", ""), "description": v.get("description", "")}
                for _, v in sorted(diffs.items())
            ]
        result.differences = diffs or []
        ed = data.get("edited_differences", [])
        if isinstance(ed, dict):
            ed = [
                {"openai": v.get("openai", ""), "gemini": v.get("gemini", ""), "description": v.get("description", "")}
                for _, v in sorted(ed.items())
            ]
        result.edited_differences = ed or result.differences.copy()
        result.choices = data.get("choices", [{"selection": "gemini", "custom_value": ""} for _ in result.differences])
        result.final_result = data.get("final_result")
        result.is_reviewed = data.get("is_reviewed", False)
        result.low_confidence = data.get("low_confidence", False)
        result.confidence_reason = data.get("confidence_reason", "")
        result.base_preference = data.get("base_preference", "gemini")
        return result


# Dev quick test
if __name__ == "__main__":
    comp = LLMComparator()
    oa = "a) 1984 ; 1978 ; 1952 ; 1942"
    gm = "a) 1984; 1978; 1952; 1942; 1991"
    diffs = comp.compare_ocr_results_sync(oa, gm)
    print(json.dumps(diffs, indent=2, ensure_ascii=False))
