from typing import Dict, List
import re, yaml

# Helper function to convert all strings in a list to lowercase
def _lower_list(lst):
    return [s.lower() for s in lst]

# Load validation rules from the configuration dictionary
def load_rules(cfg: dict) -> dict:
    v = cfg.get("validator", {})  # Get the validator section from config
    rules = {
        "forbidden": v.get("forbidden_phrases", []),  # List of forbidden regex patterns
        "measures": _lower_list(v.get("measures", [])),  # Lowercased list of measure keywords
        "foundation": _lower_list(v.get("foundation", [])),  # Lowercased list of foundation keywords
        "obstruction": _lower_list(v.get("obstruction", [])),  # Lowercased list of obstruction keywords
        "risks": _lower_list(v.get("risks", [])),  # Lowercased list of risk keywords
        "red_if": set(v.get("red_if", [])),  # Set of flags that trigger red status
        "yellow_if": set(v.get("yellow_if", [])),  # Set of flags that trigger yellow status
    }
    return rules

# Validate a sample prediction against the rules
def validate(sample: Dict[str, str], cfg: dict) -> Dict[str, object]:
    rules = load_rules(cfg)  # Load the validation rules
    text = sample["prediction"].lower()  # Lowercase the prediction text for case-insensitive checks
    inp = sample["input"].lower()  # Lowercase the input text for case-insensitive checks
    flags: List[str] = []  # List to collect validation flags/issues
    hits = {"measure": False, "foundation": False, "obstruction": False, "risk": False}  # Track hits for categories

    # Check for forbidden phrases using regex
    for pat in rules["forbidden"]:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append("verbotene Phrase")  # Add flag if forbidden phrase found
            break  # Stop checking further patterns

    # Check if any measure keyword is present in prediction
    if any(w in text for w in rules["measures"]):
        hits["measure"] = True
    else:
        flags.append("keine Maßnahme genannt")  # Flag if no measure mentioned

    # Check if any foundation keyword is present in prediction
    if any(w in text for w in rules["foundation"]):
        hits["foundation"] = True
    else:
        flags.append("Gründung nicht benannt")  # Flag if foundation not mentioned

    # Check obstruction: if present in input, must be addressed in prediction
    if any(k in inp for k in rules["obstruction"]):
        if any(w in text for w in rules["obstruction"]):
            hits["obstruction"] = True
        else:
            flags.append("Bohrhindernis ignoriert")  # Flag if obstruction ignored

    # Check if any risk keyword is present in prediction
    if any(w in text for w in rules["risks"]):
        hits["risk"] = True

    # Determine overall status based on flags
    if any(r in flags for r in rules["red_if"]):
        status = "red"
    elif any(y in flags for y in rules["yellow_if"]):
        status = "yellow"
    else:
        status = "green"

    # Return validation result
    return {"status": status, "flags": flags, "hits": hits}
