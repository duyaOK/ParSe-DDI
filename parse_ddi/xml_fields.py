"""Single-drug XML field extraction and alias matching."""

from __future__ import annotations
import html
import re
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any

TEXT_FIELDS = (
    "description",
    "indication",
    "pharmacodynamics",
    "mechanism_of_action",
    "toxicity",
    "metabolism",
    "absorption",
    "half_life",
    "protein_binding",
    "route_of_elimination",
    "volume_of_distribution",
    "clearance",
)
LIST_FIELDS = (
    "groups",
    "synonyms",
    "categories",
    "affected_organisms",
    "atc_codes",
    "atc_levels",
    "food_interactions",
    "targets",
    "enzymes",
    "transporters",
    "carriers",
    "pathways",
)
CLASSIFICATION_FIELDS = ("direct_parent", "kingdom", "superclass", "class", "subclass")
INTERACTION_PATTERNS = (
    "drug interaction",
    "drug interactions",
    "interact with",
    "interacts with",
    "interaction with",
    "combined with",
    "combination with",
    "concomitant use",
    "concomitant administration",
    "coadministration",
    "co-administered",
    "coadministered",
    "administered with",
    "used with",
    "used in combination with",
    "when combined with",
    "may increase the",
    "may decrease the",
    "risk or severity",
    "serum concentration",
    "anticoagulant activities of",
)


def strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in list(elem) if strip_ns(child.tag) == name]


def child(elem: ET.Element, name: str) -> ET.Element | None:
    for item in children(elem, name):
        return item
    return None


def child_text(elem: ET.Element, name: str) -> str:
    item = child(elem, name)
    return item.text if item is not None and item.text else ""


def text_of(elem: ET.Element | None) -> str:
    return elem.text if elem is not None and elem.text else ""


def remove_interaction_sentences(text: str) -> tuple[str, int]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []
    removed = 0
    for sentence in sentences:
        lower = sentence.lower()
        if any(pattern in lower for pattern in INTERACTION_PATTERNS):
            removed += 1
            continue
        kept.append(sentence)
    return " ".join(kept), removed


def clean_text(value: Any, max_chars: int, remove_interaction: bool) -> tuple[str, int]:
    if value is None:
        return "unknown", 0
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[A-Z]\d+\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return "unknown", 0
    removed = 0
    if remove_interaction:
        text, removed = remove_interaction_sentences(text)
    text = text.strip()
    if not text:
        return "unknown", removed
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip()
    return text, removed


def clean_list(
    values: list[Any],
    max_items: int,
    max_chars: int,
    remove_interaction: bool,
) -> tuple[list[str], int]:
    cleaned: list[str] = []
    seen: set[str] = set()
    removed_total = 0
    for value in values:
        item, removed = clean_text(value, max_chars, remove_interaction)
        removed_total += removed
        if item == "unknown" or item in seen:
            continue
        cleaned.append(item)
        seen.add(item)
        if len(cleaned) >= max_items:
            break
    return cleaned, removed_total


def empty_record(source: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": "unknown",
        "drug_type": "unknown",
        "state": "unknown",
        **{field: "unknown" for field in TEXT_FIELDS},
        "classification": {field: "unknown" for field in CLASSIFICATION_FIELDS},
        **{field: [] for field in LIST_FIELDS},
        "source": source,
        "profile_type": "conservative_no_ddi",
        "safety": {
            "skipped_drug_interactions": True,
            "removed_interaction_sentence_count": 0,
            "text_contains_forbidden_phrases": False,
        },
    }
    return record


def parse_primary_drugbank_id(drug_elem: ET.Element) -> str | None:
    first_id = None
    for id_elem in children(drug_elem, "drugbank-id"):
        text = (id_elem.text or "").strip()
        if not text:
            continue
        if first_id is None:
            first_id = text
        if id_elem.attrib.get("primary", "").lower() == "true":
            return text
    return first_id


def parse_groups(drug_elem: ET.Element) -> list[str]:
    group_elem = child(drug_elem, "groups")
    if group_elem is None:
        return []
    return [text_of(item) for item in children(group_elem, "group")]


def parse_classification(
    drug_elem: ET.Element, max_chars: int, remove_interaction: bool
) -> tuple[dict[str, str], int]:
    classification = {field: "unknown" for field in CLASSIFICATION_FIELDS}
    elem = child(drug_elem, "classification")
    if elem is None:
        return classification, 0
    xml_names = {
        "direct_parent": "direct-parent",
        "kingdom": "kingdom",
        "superclass": "superclass",
        "class": "class",
        "subclass": "subclass",
    }
    removed_total = 0
    for field, xml_name in xml_names.items():
        value, removed = clean_text(
            child_text(elem, xml_name), max_chars, remove_interaction
        )
        classification[field] = value
        removed_total += removed
    return classification, removed_total


def parse_simple_list(
    drug_elem: ET.Element, container_name: str, item_name: str
) -> list[str]:
    container = child(drug_elem, container_name)
    if container is None:
        return []
    return [text_of(item) for item in children(container, item_name)]


def parse_categories(drug_elem: ET.Element) -> list[str]:
    values: list[str] = []
    container = child(drug_elem, "categories")
    if container is None:
        return values
    for item in children(container, "category"):
        values.append(
            child_text(item, "category") or child_text(item, "name") or text_of(item)
        )
    return values


def parse_atc(drug_elem: ET.Element) -> tuple[list[str], list[str]]:
    codes: list[str] = []
    levels: list[str] = []
    container = child(drug_elem, "atc-codes")
    if container is None:
        return codes, levels
    for atc in children(container, "atc-code"):
        code = atc.attrib.get("code") or text_of(atc)
        if code:
            codes.append(code)
        for level in children(atc, "level"):
            level_code = level.attrib.get("code", "").strip()
            level_text = text_of(level).strip()
            if level_code and level_text:
                levels.append(f"{level_code}: {level_text}")
            elif level_code or level_text:
                levels.append(level_code or level_text)
    return codes, levels


def parse_action_list(parent: ET.Element) -> list[str]:
    actions = child(parent, "actions")
    if actions is None:
        return []
    return [text_of(item) for item in children(actions, "action") if text_of(item)]


def parse_gene_name(parent: ET.Element) -> str:
    poly = child(parent, "polypeptide")
    if poly is None:
        return ""
    return child_text(poly, "gene-name")


def parse_bio_entities(
    drug_elem: ET.Element, container_name: str, item_name: str
) -> list[str]:
    values: list[str] = []
    container = child(drug_elem, container_name)
    if container is None:
        return values
    for item in children(container, item_name):
        parts = [child_text(item, "name")]
        organism = child_text(item, "organism")
        actions = parse_action_list(item)
        gene = parse_gene_name(item)
        if organism:
            parts.append(f"organism: {organism}")
        if actions:
            parts.append(f"actions: {', '.join(actions)}")
        if gene:
            parts.append(f"gene: {gene}")
        value = " | ".join(part for part in parts if part)
        if value:
            values.append(value)
    return values


def parse_pathways(drug_elem: ET.Element) -> list[str]:
    values: list[str] = []
    container = child(drug_elem, "pathways")
    if container is None:
        return values
    for item in children(container, "pathway"):
        name = child_text(item, "name")
        category = child_text(item, "category")
        if name and category:
            values.append(f"{name} | category: {category}")
        elif name or category:
            values.append(name or category)
    return values


def add_removed(counter: Counter[str], field: str, count: int) -> None:
    if count:
        counter[field] += count


def parse_drug_record(
    elem: ET.Element,
    max_list_items: int,
    max_field_chars: int,
    remove_interaction: bool,
) -> tuple[dict[str, Any], Counter[str]]:
    record = empty_record("drugbank_xml")
    removed_by_field: Counter[str] = Counter()
    record["drug_type"] = elem.attrib.get("type", "").strip() or "unknown"
    for field, xml_name in {
        "name": "name",
        "state": "state",
        "description": "description",
        "indication": "indication",
        "pharmacodynamics": "pharmacodynamics",
        "mechanism_of_action": "mechanism-of-action",
        "toxicity": "toxicity",
        "metabolism": "metabolism",
        "absorption": "absorption",
        "half_life": "half-life",
        "protein_binding": "protein-binding",
        "route_of_elimination": "route-of-elimination",
        "volume_of_distribution": "volume-of-distribution",
        "clearance": "clearance",
    }.items():
        value, removed = clean_text(
            child_text(elem, xml_name), max_field_chars, remove_interaction
        )
        record[field] = value
        add_removed(removed_by_field, field, removed)

    list_sources = {
        "groups": parse_groups(elem),
        "synonyms": parse_simple_list(elem, "synonyms", "synonym"),
        "categories": parse_categories(elem),
        "affected_organisms": parse_simple_list(
            elem, "affected-organisms", "affected-organism"
        ),
        "food_interactions": parse_simple_list(
            elem, "food-interactions", "food-interaction"
        ),
        "targets": parse_bio_entities(elem, "targets", "target"),
        "enzymes": parse_bio_entities(elem, "enzymes", "enzyme"),
        "transporters": parse_bio_entities(elem, "transporters", "transporter"),
        "carriers": parse_bio_entities(elem, "carriers", "carrier"),
        "pathways": parse_pathways(elem),
    }
    for field, values in list_sources.items():
        cleaned, removed = clean_list(
            values, max_list_items, max_field_chars, remove_interaction
        )
        record[field] = cleaned
        add_removed(removed_by_field, field, removed)

    atc_codes, atc_levels = parse_atc(elem)
    record["atc_codes"], removed = clean_list(
        atc_codes, max_list_items, max_field_chars, False
    )
    add_removed(removed_by_field, "atc_codes", removed)
    record["atc_levels"], removed = clean_list(
        atc_levels, max_list_items, max_field_chars, remove_interaction
    )
    add_removed(removed_by_field, "atc_levels", removed)

    classification, removed = parse_classification(
        elem, max_field_chars, remove_interaction
    )
    record["classification"] = classification
    add_removed(removed_by_field, "classification", removed)
    record["safety"]["removed_interaction_sentence_count"] = sum(
        removed_by_field.values()
    )
    return record, removed_by_field


def build_alias_automaton(aliases: set[str]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = [{"next": {}, "fail": 0, "out": []}]
    for alias in aliases:
        state = 0
        for char in alias:
            next_map = nodes[state]["next"]
            if char not in next_map:
                next_map[char] = len(nodes)
                nodes.append({"next": {}, "fail": 0, "out": []})
            state = next_map[char]
        nodes[state]["out"].append(alias)

    queue = []
    for state in nodes[0]["next"].values():
        nodes[state]["fail"] = 0
        queue.append(state)
    for state in queue:
        for char, next_state in nodes[state]["next"].items():
            fail_state = nodes[state]["fail"]
            while fail_state and char not in nodes[fail_state]["next"]:
                fail_state = nodes[fail_state]["fail"]
            nodes[next_state]["fail"] = nodes[fail_state]["next"].get(char, 0)
            nodes[next_state]["out"].extend(nodes[nodes[next_state]["fail"]]["out"])
            queue.append(next_state)
    return nodes


def is_boundary(text: str, start: int, end: int, alias: str) -> bool:
    if not re.search(r"[a-z0-9]", alias):
        return True
    left_ok = start == 0 or not (
        "a" <= text[start - 1] <= "z" or "0" <= text[start - 1] <= "9"
    )
    right_ok = end >= len(text) or not (
        "a" <= text[end] <= "z" or "0" <= text[end] <= "9"
    )
    return left_ok and right_ok


def find_alias_spans(
    text: str, automaton: list[dict[str, Any]]
) -> tuple[list[tuple[int, int, str]], set[str]]:
    lower = text.lower()
    state = 0
    candidates: list[tuple[int, int, str]] = []
    hit_aliases: set[str] = set()
    for end_index, char in enumerate(lower):
        while state and char not in automaton[state]["next"]:
            state = automaton[state]["fail"]
        state = automaton[state]["next"].get(char, 0)
        for alias in automaton[state]["out"]:
            start = end_index - len(alias) + 1
            end = end_index + 1
            if is_boundary(lower, start, end, alias):
                candidates.append((start, end, alias))
                hit_aliases.add(alias)

    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, str]] = []
    cursor = -1
    for start, end, alias in candidates:
        if start < cursor:
            continue
        selected.append((start, end, alias))
        cursor = end
    return selected, hit_aliases
