from typing import Dict, List
import re, yaml

def _lower_list(lst):
    return [s.lower() for s in lst]

def load_rules(cfg: dict) -> dict:
    v = cfg.get("validator", {})
    rules = {
        "forbidden": v.get("forbidden_phrases", []),
        "measures": _lower_list(v.get("measures", [])),
        "foundation": _lower_list(v.get("foundation", [])),
        "obstruction": _lower_list(v.get("obstruction", [])),
        "risks": _lower_list(v.get("risks", [])),
        "red_if": set(v.get("red_if", [])),
        "yellow_if": set(v.get("yellow_if", [])),
    }
    return rules

def validate(sample: Dict[str, str], cfg: dict) -> Dict[str, object]:
    rules = load_rules(cfg)
    text = sample["prediction"].lower()
    inp = sample["input"].lower()
    flags: List[str] = []
    hits = {"measure": False, "foundation": False, "obstruction": False, "risk": False}

    for pat in rules["forbidden"]:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append("verbotene Phrase")
            break

    if any(w in text for w in rules["measures"]):
        hits["measure"] = True
    else:
        flags.append("keine Maßnahme genannt")

    if any(w in text for w in rules["foundation"]):
        hits["foundation"] = True
    else:
        flags.append("Gründung nicht benannt")

    if any(k in inp for k in rules["obstruction"]):
        if any(w in text for w in rules["obstruction"]):
            hits["obstruction"] = True
        else:
            flags.append("Bohrhindernis ignoriert")

    if any(w in text for w in rules["risks"]):
        hits["risk"] = True

    if any(r in flags for r in rules["red_if"]):
        status = "red"
    elif any(y in flags for y in rules["yellow_if"]):
        status = "yellow"
    else:
        status = "green"

    return {"status": status, "flags": flags, "hits": hits}
