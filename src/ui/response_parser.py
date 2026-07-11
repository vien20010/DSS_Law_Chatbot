import re
from typing import Literal

SectionKey = Literal["legal_basis", "recommendation", "verification"]

SECTION_MAP: dict[str, SectionKey] = {
    "cơ sở pháp lý": "legal_basis",
    "căn cứ pháp lý": "legal_basis",
    "legal basis": "legal_basis",
    "recommendation": "recommendation",
    "khuyến nghị": "recommendation",
    "lời khuyên": "recommendation",
    "kiểm chứng thực tế": "verification",
    "case study": "verification",
    "verification": "verification",
    "thực tế": "verification",
}


def parse_agent_response(text: str) -> dict[SectionKey, str]:
    result: dict[SectionKey, str] = {
        "legal_basis": "",
        "recommendation": "",
        "verification": "",
    }

    parts = re.split(r"^#{2,3}\s+", text, flags=re.MULTILINE)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        first_line = part.split("\n")[0].strip().lower()
        for keyword, key in SECTION_MAP.items():
            if keyword in first_line:
                result[key] = part
                break

    return result


def extract_urls(text: str) -> list[str]:
    return re.findall(r"https?://[^\s)]+", text)


def strip_section_header(text: str) -> str:
    return re.sub(r"^[^\n]*?\n", "", text, count=1).strip()
