"""Rebuild pharmacological text from an authorized DrugBank XML export."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import inchi

from .xml_fields import (
    CLASSIFICATION_FIELDS,
    child,
    child_text,
    children,
    parse_drug_record,
    parse_primary_drugbank_id,
    parse_simple_list,
    strip_ns,
)
from .xml_fields import build_alias_automaton, find_alias_spans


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
    "categories",
    "affected_organisms",
    "atc_codes",
    "atc_levels",
    "targets",
    "enzymes",
    "transporters",
    "carriers",
    "pathways",
)
IDENTIFIER_RE = re.compile(r"\b(?:DB\d+|CID\d+|STITCH(?:\S+)?)\b", re.I)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
PLACEHOLDER_RE = re.compile(
    r"\[(?:removed|unknown|drug_name_removed)\]|\b(?:n/?a|null)\b", re.I
)
# High-specificity DDI templates only. Generic pharmacokinetic phrases such as
# "serum concentration" are valid single-drug semantics and are not leakage.
DDI_PATTERNS = (
    "drug interaction",
    "drug interactions",
    "drug-interaction",
    "interacts with",
    "interaction with",
    "when combined with",
    "coadministered",
    "co-administered",
    "concomitant use",
    "concomitant administration",
    "may increase the",
    "may decrease the",
    "risk or severity",
    "therapeutic efficacy can be increased",
    "therapeutic efficacy can be decreased",
    "anticoagulant activities of",
    "ddi description",
    "pair label",
    "relation template",
)
DDI_RE = re.compile("|".join(re.escape(value) for value in DDI_PATTERNS), re.I)
SECTION_LABELS = {
    "drug_type": "Drug type",
    "state": "State",
    "groups": "Groups",
    "description": "Description",
    "indication": "Indication",
    "pharmacodynamics": "Pharmacodynamics",
    "mechanism_of_action": "Mechanism of action",
    "toxicity": "Toxicity and safety",
    "metabolism": "Metabolism",
    "absorption": "Absorption",
    "half_life": "Half life",
    "protein_binding": "Protein binding",
    "route_of_elimination": "Route of elimination",
    "volume_of_distribution": "Volume of distribution",
    "clearance": "Clearance",
    "targets": "Targets",
    "enzymes": "Enzymes",
    "transporters": "Transporters",
    "carriers": "Carriers",
    "pathways": "Pathways",
    "classification": "Classification",
    "categories": "Drug categories",
    "atc_codes": "ATC codes",
    "atc_levels": "ATC levels",
    "affected_organisms": "Affected organisms",
}


def canonical_smiles(value: str | None) -> str | None:
    if not value:
        return None
    mol = Chem.MolFromSmiles(str(value))
    return None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=True)


def smiles_inchikey(value: str | None) -> str | None:
    if not value:
        return None
    mol = Chem.MolFromSmiles(str(value))
    if mol is None:
        return None
    try:
        return inchi.MolToInchiKey(mol) or None
    except Exception:
        return None


def calculated_property(elem, kind: str) -> str | None:
    container = child(elem, "calculated-properties")
    if container is None:
        return None
    for prop in children(container, "property"):
        if child_text(prop, "kind").strip().lower() == kind.lower():
            return child_text(prop, "value").strip() or None
    return None


def all_dbids(elem) -> list[str]:
    return [
        str(item.text).strip()
        for item in children(elem, "drugbank-id")
        if item.text and str(item.text).strip()
    ]


def compact_alias(value: str, minimum: int) -> str | None:
    value = re.sub(r"\s+", " ", str(value).strip().lower()).strip(" .,;:()[]{}")
    if len(value) < minimum or len(value) > 100 or value.isdigit():
        return None
    return value


def remove_aliases(text: str, automaton) -> str:
    spans, _ = find_alias_spans(text, automaton)
    if not spans:
        return text
    pieces, cursor = [], 0
    for start, end, _alias in spans:
        pieces.append(text[cursor:start])
        pieces.append(" ")
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def remove_ddi_sentences(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+|[\r\n]+", text)
    return " ".join(
        sentence for sentence in sentences if sentence and not DDI_RE.search(sentence)
    )


def sanitize(value: str, alias_automaton) -> str:
    text = re.sub(r"\[[A-Z]\d+\]", " ", str(value))
    text = URL_RE.sub(" ", text)
    text = IDENTIFIER_RE.sub(" ", text)
    text = remove_ddi_sentences(text)
    text = remove_aliases(text, alias_automaton)
    text = PLACEHOLDER_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" .;,:")
    if text.lower() in {
        "",
        "unknown",
        "none",
        "removed",
        "not available",
        "unavailable",
        "missing",
    }:
        return ""
    return text


def raw_values(record: dict) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    values["drug_type"] = [record.get("drug_type", "")]
    values["state"] = [record.get("state", "")]
    for field in TEXT_FIELDS:
        values[field] = [record.get(field, "")]
    for field in LIST_FIELDS:
        values[field] = list(record.get(field, []))
    classification = record.get("classification", {})
    values["classification"] = [
        f"{key.replace('_', ' ')}: {classification.get(key, '')}"
        for key in CLASSIFICATION_FIELDS
    ]
    return values


def build_strict_text(
    record: dict, alias_automaton, max_chars=8000
) -> tuple[str, dict[str, bool]]:
    values = raw_values(record)
    sections = []
    presence = {}
    for field, label in SECTION_LABELS.items():
        cleaned = []
        for value in values[field]:
            item = sanitize(value, alias_automaton)
            if item and item not in cleaned:
                cleaned.append(item)
        presence[field] = bool(cleaned)
        if cleaned:
            sections.append(f"{label}: {'; '.join(cleaned)}.")
    text = "\n".join(sections)
    return text[:max_chars].rstrip(), presence


def scan_profiles(
    dataset: str, profiles: dict[str, dict], smiles_by_id: dict[str, str]
) -> list[dict]:
    hits = []
    patterns = (
        ("IDENTIFIER", IDENTIFIER_RE),
        ("URL", URL_RE),
        ("DDI", DDI_RE),
        ("PLACEHOLDER", PLACEHOLDER_RE),
    )
    long_smiles = [
        (drug_id, value) for drug_id, value in smiles_by_id.items() if len(value) >= 8
    ]
    for drug_id, payload in profiles.items():
        text = payload["text"]
        for category, pattern in patterns:
            for match in pattern.finditer(text):
                hits.append(
                    {
                        "dataset": dataset,
                        "drug_id": drug_id,
                        "hit_type": category,
                        "matched": match.group(0),
                        "context": text[max(0, match.start() - 80) : match.end() + 80],
                    }
                )
        for source_id, smiles in long_smiles:
            if smiles in text:
                start = text.index(smiles)
                hits.append(
                    {
                        "dataset": dataset,
                        "drug_id": drug_id,
                        "hit_type": "SMILES",
                        "matched": source_id,
                        "context": text[max(0, start - 80) : start + len(smiles) + 80],
                    }
                )
    return hits


def save(base, dataset, profiles, smiles):
    hits = scan_profiles(dataset, profiles, smiles)
    if hits:
        raise ValueError(f"{dataset} failed the profile check ({len(hits)} hits)")
    output = base / dataset
    output.mkdir(parents=True, exist_ok=True)
    with (output / "semantic_profiles.json").open("x") as handle:
        json.dump(profiles, handle, ensure_ascii=False)
    if dataset == "twosides":
        with (output / "semantic_available.json").open("x") as handle:
            json.dump({k: v["semantic_available"] for k, v in profiles.items()}, handle)


def build(xml, data, output):
    def mapping(dataset):
        frame = pd.read_csv(data / dataset / "splits/S1/drug_smiles.csv")
        return dict(zip(frame.drug_id.astype(str), frame.smiles.astype(str)))

    db_smiles = mapping("ryu_ddi")
    db25_smiles = mapping("drugbank2025")
    twosides = json.loads((data / "twosides/id2drug.json").read_text())
    formal_ids = set(db_smiles) | set(db25_smiles)
    formal_ids.update(
        str(value["db"]) for value in twosides.values() if value.get("db")
    )
    query_canonical = {
        value
        for record in twosides.values()
        if (value := canonical_smiles(record.get("smiles")))
    }
    query_inchikey = {
        value
        for record in twosides.values()
        if (value := smiles_inchikey(record.get("smiles")))
    }
    query_canonical.update(
        value
        for raw in (*db_smiles.values(), *db25_smiles.values())
        if (value := canonical_smiles(raw))
    )
    query_inchikey.update(
        value
        for raw in (*db_smiles.values(), *db25_smiles.values())
        if (value := smiles_inchikey(raw))
    )

    aliases = set()
    id_to_primary = {}
    structure_index = {"canonical": defaultdict(set), "inchikey": defaultdict(set)}
    records = {}
    xml_top_level_count = 0
    context = ET.iterparse(xml, events=("start", "end"))
    tag_stack = []
    for event, elem in context:
        if event == "start":
            tag_stack.append(strip_ns(elem.tag))
            continue
        parent_tag = tag_stack[-2] if len(tag_stack) >= 2 else None
        if strip_ns(elem.tag) != "drug" or parent_tag != "drugbank":
            tag_stack.pop()
            continue
        xml_top_level_count += 1
        ids = all_dbids(elem)
        primary = parse_primary_drugbank_id(elem)
        if not primary:
            elem.clear()
            tag_stack.pop()
            continue
        for drug_id in ids:
            id_to_primary[drug_id] = primary
        name = child_text(elem, "name")
        if alias := compact_alias(name, 2):
            aliases.add(alias)
        for synonym in parse_simple_list(elem, "synonyms", "synonym"):
            if alias := compact_alias(synonym, 4):
                aliases.add(alias)
        raw_smiles = calculated_property(elem, "SMILES")
        canonical = canonical_smiles(raw_smiles)
        key = calculated_property(elem, "InChIKey") or smiles_inchikey(raw_smiles)
        if canonical:
            structure_index["canonical"][canonical].add(primary)
        if key:
            structure_index["inchikey"][key].add(primary)
        capture = (
            bool(set(ids) & formal_ids)
            or canonical in query_canonical
            or key in query_inchikey
        )
        if capture:
            record, _removed = parse_drug_record(elem, 20, 1000, True)
            record["primary_drugbank_id"] = primary
            record["all_drugbank_ids"] = ids
            record["canonical_smiles"] = canonical
            record["inchikey"] = key
            records[primary] = record
        elem.clear()
        tag_stack.pop()

    alias_automaton = build_alias_automaton(aliases)
    strict_by_primary = {}
    for primary, record in records.items():
        text, presence = build_strict_text(record, alias_automaton)
        strict_by_primary[primary] = {
            "text": text,
            "semantic_available": bool(text),
            "allowed_field_presence": presence,
            "source": "DrugBank XML",
        }

    for dataset, smiles_map in (("ryu_ddi", db_smiles), ("drugbank2025", db25_smiles)):
        resolved_primary = {}
        mapping_level = {}
        for drug_id, raw_smiles in smiles_map.items():
            primary = id_to_primary.get(drug_id)
            level = "EXACT_DRUGBANK_ID" if primary else None
            if not primary:
                candidates = sorted(
                    structure_index["canonical"].get(
                        canonical_smiles(raw_smiles), set()
                    )
                )
                if len(candidates) == 1:
                    primary, level = candidates[0], "UNIQUE_CANONICAL_SMILES"
            if not primary:
                candidates = sorted(
                    structure_index["inchikey"].get(smiles_inchikey(raw_smiles), set())
                )
                if len(candidates) == 1:
                    primary, level = candidates[0], "UNIQUE_INCHIKEY"
            if primary:
                resolved_primary[drug_id] = primary
                mapping_level[drug_id] = level
        profiles = {}
        for drug_id in smiles_map:
            primary = resolved_primary.get(drug_id)
            payload = strict_by_primary.get(
                primary,
                {
                    "text": "",
                    "semantic_available": False,
                    "allowed_field_presence": {},
                    "source": "XML_NOT_FOUND",
                },
            )
            profiles[drug_id] = {
                **payload,
                "xml_entry_found": primary is not None,
                "source_primary_drugbank_id": primary,
                "mapping_level": mapping_level.get(drug_id),
            }

        save(output, dataset, profiles, smiles_map)

    twosides_profiles = {}
    for twosides_id, item in sorted(twosides.items(), key=lambda pair: int(pair[0])):
        existing = item.get("db")
        canonical = canonical_smiles(item.get("smiles"))
        key = smiles_inchikey(item.get("smiles"))
        canonical_candidates = sorted(
            structure_index["canonical"].get(canonical, set())
        )
        key_candidates = sorted(structure_index["inchikey"].get(key, set()))
        mapped = id_to_primary.get(existing) if existing else None
        level = "LEVEL1_EXISTING_DBID" if mapped else None
        status, rejection = (
            ("MAPPED", "") if mapped else ("UNMAPPED", "NO_UNIQUE_OFFLINE_MATCH")
        )
        structure_verified = bool(
            mapped and (mapped in canonical_candidates or mapped in key_candidates)
        )
        if (
            mapped
            and canonical_candidates
            and mapped not in canonical_candidates
            and key_candidates
            and mapped not in key_candidates
        ):
            mapped, level, status, rejection = (
                None,
                None,
                "REJECTED",
                "EXISTING_ID_STRUCTURE_CONFLICT",
            )
            structure_verified = False
        if not mapped and len(canonical_candidates) == 1:
            mapped, level, status, rejection, structure_verified = (
                canonical_candidates[0],
                "LEVEL2_CANONICAL_SMILES",
                "MAPPED",
                "",
                True,
            )
        elif not mapped and len(canonical_candidates) > 1:
            status, rejection = "REJECTED", "AMBIGUOUS_CANONICAL_SMILES"
        elif not mapped and len(key_candidates) == 1:
            mapped, level, status, rejection, structure_verified = (
                key_candidates[0],
                "LEVEL3_INCHIKEY",
                "MAPPED",
                "",
                True,
            )
        elif not mapped and len(key_candidates) > 1:
            status, rejection = "REJECTED", "AMBIGUOUS_INCHIKEY"
        payload = strict_by_primary.get(
            mapped,
            {
                "text": "",
                "semantic_available": False,
                "allowed_field_presence": {},
                "source": "UNMAPPED",
            },
        )
        semantic_available = bool(mapped and payload["text"])
        twosides_profiles[twosides_id] = {
            **payload,
            "status": status,
            "rejection": rejection,
            "mapping_level": level,
            "structure_verified": structure_verified,
            "semantic_available": semantic_available,
            "source_primary_drugbank_id": mapped,
        }

    save(
        output,
        "twosides",
        twosides_profiles,
        {k: v["smiles"] for k, v in twosides.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.xml, args.data_root, args.output or args.data_root)
