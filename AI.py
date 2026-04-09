from openai import OpenAI
import argparse
import ast
import os
import re
import time
import pandas as pd
import dotenv
import yugiquery as yq

MODEL = "nvidia/nemotron-3-nano-30b-a3b"
BASE_URL = "https://integrate.api.nvidia.com/v1"
MAX_GENERATION_TOKENS = 500
API_KEY = dotenv.get_key("key.env", "API_KEY")

SAFE_BUILTINS = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "sorted": sorted,
}

FORBIDDEN_PATTERNS = [
    r"\bimport\b",
    r"__",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bopen\s*\(",
    r"\bcompile\s*\(",
    r"\bglobals\s*\(",
    r"\blocals\s*\(",
    r"\bgetattr\s*\(",
    r"\bsetattr\s*\(",
    r"\bdelattr\s*\(",
    r"\bsubprocess\b",
    r"\bos\.\b",
    r"\bsys\.\b",
]


def get_api_key():
    return API_KEY


def load_cards_data():
    df = yq.load_latest_data("Cards")
    if df is None or not isinstance(df, pd.DataFrame):
        raise RuntimeError("Failed to load cards dataset as a pandas DataFrame.")

    required_cols = [
        "ATK",
        "DEF",
        "Level/Rank/Link",
        "Primary type",
        "Card type",
        "Name",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    df["ATK"] = pd.to_numeric(df["ATK"], errors="coerce")
    df["DEF"] = pd.to_numeric(df["DEF"], errors="coerce")
    df["Level"] = pd.to_numeric(df["Level/Rank/Link"], errors="coerce")
    df["Primary type"] = df["Primary type"].fillna("").str.strip()
    df["Card type"] = df["Card type"].fillna("").str.strip()
    if "Attribute" in df.columns:
        df["Attribute"] = df["Attribute"].fillna("").str.strip().str.upper()
    return df


def build_system_prompt(schema):
    return f"""
You are a Yu-Gi-Oh data analyst.

A pandas dataframe named cards_df exists with these columns:

{schema}

Column meanings:
- Card type: Monster Card / Spell Card / Trap Card
- Primary type: Normal Monster / Effect Monster / Fusion Monster / Synchro Monster / etc
- Level: monster level
- ATK: attack value
- DEF: defense value

Rules:
- Output ONLY valid Python pandas code
- No explanations, no text, no markdown
- Assign the final answer to variable named result
- You may use intermediate variables only if you define them first
- Prefer a single assignment that starts with: result =
- Do not use astype()
- Do not import modules
- Do not call eval/exec/open
- Do not include code fences or commentary
- Ensure all strings and brackets are properly closed
""".strip()


def extract_code(raw_text):
    text = (raw_text or "").strip()

    # Prefer fenced code if present.
    fenced_match = re.search(
        r"```(?:python)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL
    )
    if fenced_match:
        text = fenced_match.group(1).strip()

    # Remove any stray fence markers from partial outputs.
    text = re.sub(r"```(?:python)?", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "").strip()

    # Keep only lines that look like executable python, drop narrative lines.
    candidate_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "//")):
            continue
        if stripped.lower().startswith(("here", "explanation", "this", "the answer")):
            continue
        candidate_lines.append(line)

    code = "\n".join(candidate_lines).strip() if candidate_lines else text

    # Start at the first real assignment to result if one exists.
    result_assign = re.search(r"(?m)^\s*result\s*=", code)
    if result_assign:
        code = code[result_assign.start() :].strip()
        code = salvage_code(code)

    return code


def salvage_code(code):
    lines = code.splitlines()
    if not lines:
        return code

    # Keep only safe-looking assignment/expression lines and stop at obvious prose.
    kept = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", stripped) or any(
            token in stripped
            for token in [
                "cards_df",
                "pd.",
                ".sort_values",
                ".head",
                ".iloc",
                ".loc",
                "[",
            ]
        ):
            kept.append(line)
        elif kept:
            break

    if not kept:
        candidate = code.strip()
    else:
        candidate = "\n".join(kept).strip()

    # Attempt a minimal repair for truncated outputs.
    open_paren = candidate.count("(")
    close_paren = candidate.count(")")
    if open_paren > close_paren:
        candidate += ")" * (open_paren - close_paren)

    open_brack = candidate.count("[")
    close_brack = candidate.count("]")
    if open_brack > close_brack:
        candidate += "]" * (open_brack - close_brack)

    return candidate


def is_code_safe_and_complete(code):
    if not code:
        return False, "empty output"

    if code.count("(") != code.count(")") or code.count("[") != code.count("]"):
        return False, "unbalanced parentheses or brackets"

    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, code):
            return False, f"forbidden pattern matched: {pattern}"

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"

    disallowed_nodes = (
        ast.Import,
        ast.ImportFrom,
        ast.While,
        ast.For,
        ast.AsyncFor,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Lambda,
        ast.Delete,
        ast.Raise,
        ast.Assert,
        ast.Global,
        ast.Nonlocal,
    )

    has_result_assignment = False

    for node in ast.walk(tree):
        if isinstance(node, disallowed_nodes):
            return False, f"disallowed syntax: {type(node).__name__}"

        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id == "result":
                        has_result_assignment = True

    if not has_result_assignment:
        return False, "missing assignment to result"

    return True, "ok"


def normalize_result(result):
    if result is None:
        return None
    if isinstance(result, pd.Series):
        return result.to_frame()
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, (int, float)):
        # Convert scalar count/sum to single-row DataFrame
        return pd.DataFrame({"result": [result]})
    try:
        return pd.DataFrame(result)
    except Exception:
        return None


def dry_run_query(code, df):
    local_vars = {"cards_df": df, "pd": pd}
    safe_globals = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(code, safe_globals, local_vars)
        result = normalize_result(local_vars.get("result"))
        if result is None:
            return False, "result is missing or not tabular"
        return True, "ok"
    except Exception as exc:
        return False, f"runtime error: {exc}"


def extract_attribute_filter(question):
    """Extract attribute filter from question text."""
    q_lower = question.lower()
    attribute_map = {
        "earth": "EARTH",
        "fire": "FIRE",
        "water": "WATER",
        "light": "LIGHT",
        "dark": "DARK",
        "divine": "DIVINE",
        "wind": "WIND",
    }
    for keyword, attr_value in attribute_map.items():
        if keyword in q_lower:
            return f"(cards_df['Attribute'] == '{attr_value}')"
    return None


def extract_primary_type_filter(question):
    """Extract a specific monster primary type filter from question text."""
    q_lower = question.lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", q_lower)

    type_patterns = [
        (r"\blink\b", "Link Monster"),
        (r"\bxyz\b", "Xyz Monster"),
        (r"\bsynchro\b", "Synchro Monster"),
        (r"\bfusion\b", "Fusion Monster"),
        (r"\britual\b", "Ritual Monster"),
        (r"\beffect\b", "Effect Monster"),
        (r"\bnormal\b", "Normal Monster"),
    ]

    for pattern, primary_type in type_patterns:
        if re.search(pattern, normalized):
            return f"(cards_df['Primary type'] == '{primary_type}')", primary_type

    return None, None


def extract_card_type_filter(question):
    """Extract Card type filter (Monster/Spell/Trap) from question text."""
    q_lower = question.lower()

    if re.search(r"\bspell\s*cards?\b|\bspells\b", q_lower):
        return "(cards_df['Card type'] == 'Spell Card')"

    if re.search(r"\btrap\s*cards?\b|\btraps\b", q_lower):
        return "(cards_df['Card type'] == 'Trap Card')"

    if re.search(r"\bmonster\s*cards?\b", q_lower):
        return "(cards_df['Card type'] == 'Monster Card')"

    return None


def extract_name_contains_filter(question):
    """Extract card-name contains filter from natural language patterns."""
    q_lower = question.lower()

    patterns = [
        r"\b(?:with|having|contains?|containing|has|have)\s+['\"]?([a-z0-9\-\s]+?)['\"]?\s+in\s+the\s+name\b",
        r"\bname\s+contains?\s+['\"]?([a-z0-9\-\s]+?)['\"]?\b",
        r"\bcards?\s+containing\s+['\"]?([a-z0-9\-\s]+?)['\"]?\b",
        r"\bhave\s+['\"]?([a-z0-9\-\s]+?)['\"]?\s+in\s+the\s+name\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, q_lower)
        if not match:
            continue

        term = re.sub(r"\s+", " ", match.group(1)).strip(" -?.,\"'")
        if term and term not in {"name", "card", "cards"}:
            return f"(cards_df['Name'].str.contains({term!r}, case=False, na=False))"

    return None


def extract_pendulum_scale_filter(question):
    """Extract a specific Pendulum Scale equality filter, if requested."""
    q_lower = question.lower()
    match = re.search(r"pendulum\s+scale\s*(?:is\s*)?(\d+)", q_lower)
    if not match:
        return None
    return f"(cards_df['Pendulum Scale'] == '{match.group(1)}')"


def extract_stat_filters(question):
    """Extract deterministic ATK/DEF exact, range, and threshold filters."""
    q_lower = question.lower()
    stat_aliases = {
        "atk": "ATK",
        "attack": "ATK",
        "def": "DEF",
        "defense": "DEF",
        "defence": "DEF",
    }
    filters = []

    def col_for(token):
        return stat_aliases.get(token.lower())

    def add_filter(filter_text):
        if filter_text and filter_text not in filters:
            filters.append(filter_text)

    range_patterns = [
        r"\b(atk|attack|def|defense|defence)\s+between\s+(\d+)\s+(?:and|to)\s+(\d+)\b",
        r"\bbetween\s+(\d+)\s+(?:and|to)\s+(\d+)\s+(atk|attack|def|defense|defence)\b",
    ]
    for pattern in range_patterns:
        match = re.search(pattern, q_lower)
        if not match:
            continue

        if match.re.pattern.startswith("\\b(atk"):
            token, low, high = match.group(1), match.group(2), match.group(3)
        else:
            low, high, token = match.group(1), match.group(2), match.group(3)

        col = col_for(token)
        low_n = int(low)
        high_n = int(high)
        if low_n > high_n:
            low_n, high_n = high_n, low_n
        add_filter(f"(cards_df['{col}'] >= {low_n})")
        add_filter(f"(cards_df['{col}'] <= {high_n})")

    threshold_patterns = [
        (
            r"\b(atk|attack|def|defense|defence)\s+(?:at least|minimum|min)\s+(\d+)\b",
            ">=",
        ),
        (
            r"\b(atk|attack|def|defense|defence)\s+(?:above|over|greater than|more than)\s+(\d+)\b",
            ">",
        ),
        (
            r"\b(atk|attack|def|defense|defence)\s+(?:at most|maximum|max)\s+(\d+)\b",
            "<=",
        ),
        (
            r"\b(atk|attack|def|defense|defence)\s+(?:below|under|less than)\s+(\d+)\b",
            "<",
        ),
        (
            r"\b(?:at least|minimum|min)\s+(\d+)\s+(atk|attack|def|defense|defence)\b",
            ">=",
        ),
        (
            r"\b(?:above|over|greater than|more than)\s+(\d+)\s+(atk|attack|def|defense|defence)\b",
            ">",
        ),
        (
            r"\b(?:at most|maximum|max)\s+(\d+)\s+(atk|attack|def|defense|defence)\b",
            "<=",
        ),
        (
            r"\b(?:below|under|less than)\s+(\d+)\s+(atk|attack|def|defense|defence)\b",
            "<",
        ),
    ]
    for pattern, op in threshold_patterns:
        match = re.search(pattern, q_lower)
        if not match:
            continue

        if pattern.startswith(r"\b(atk"):
            token, value = match.group(1), int(match.group(2))
        else:
            value, token = int(match.group(1)), match.group(2)

        col = col_for(token)
        add_filter(f"(cards_df['{col}'] {op} {value})")

    exact_patterns = [
        r"\bwith\s+(?:exactly\s+)?(\d+)\s*(atk|attack|def|defense|defence)\b",
        r"\b(atk|attack|def|defense|defence)\s*(?:is\s*)?(?:exactly\s*|=\s*|equal to\s*)(\d+)\b",
        r"\b(atk|attack|def|defense|defence)\s+(\d+)\b",
        r"\b(?:exactly|equal to)\s+(\d+)\s*(atk|attack|def|defense|defence)\b",
        r"\b(?:zero|0)\s*(atk|attack|def|defense|defence)\b",
    ]
    for pattern in exact_patterns:
        match = re.search(pattern, q_lower)
        if not match:
            continue

        if "zero" in pattern:
            token = match.group(1)
            value = 0
        elif pattern.startswith(r"\b(atk"):
            token, value = match.group(1), int(match.group(2))
        elif pattern.startswith(r"\b(?:exactly"):
            value, token = int(match.group(1)), match.group(2)
        else:
            value, token = int(match.group(1)), match.group(2)

        col = col_for(token)
        add_filter(f"(cards_df['{col}'] == {value})")

    return filters


def extract_link_or_level_filter(question, primary_type=None):
    """Extract Link, Rank, or Level constraint from question text."""
    q_lower = question.lower()

    # Check for Link Rank pattern: "link N" or "link-N"
    link_match = re.search(r"link\s*-?\s*(\d+)", q_lower)
    if link_match:
        link_rank = link_match.group(1)
        return f"(cards_df['Level/Rank/Link'] == '{link_rank}')"

    rank_match = re.search(r"rank\s*-?\s*(\d+)", q_lower)
    if rank_match:
        rank_val = rank_match.group(1)
        return f"(cards_df['Level/Rank/Link'] == '{rank_val}')"

    # Check for Level pattern: "level N" or "level-N"
    level_match = re.search(r"level\s*-?\s*(\d+)", q_lower)
    if level_match:
        level_val = level_match.group(1)
        if primary_type == "Xyz Monster":
            return f"(cards_df['Level/Rank/Link'] == '{level_val}')"
        return f"(cards_df['Level'] == {level_val})"

    return None


def extract_requested_limit(question):
    """Extract an explicit row-count request (e.g. top 5, show 10)."""
    q_lower = question.lower()

    patterns = [
        r"\btop\s+(\d+)\b",
        r"\b(?:which|show|list|give|find)\s+(?:me\s+)?(?:the\s+)?(\d+)\b",
        r"\bwhat are the (\d+) ",
        r"\bthe (\d+) cards? with",
        r"\b(\d+) cards? with",
        r"\b(\d+) cards? that",
        r"\b(\d+) cards? having",
        r"\b(\d+) cards? in",
        r"\b(\d+) with",
    ]
    for pattern in patterns:
        match = re.search(pattern, q_lower)
        if match:
            return int(match.group(1))
    return None


def get_sort_preferences(question):
    """Infer sort column and direction for ranking-style queries."""
    q_lower = question.lower()

    # Multi-column sort detection
    sort_cols = []
    sort_dirs = []

    # Detect ATK/DEF sort intent
    atk_high = bool(
        re.search(
            r"(highest|strongest|maximum|max|top).*atk|atk.*(highest|strongest|maximum|max|top)",
            q_lower,
        )
    )
    atk_low = bool(
        re.search(
            r"(lowest|weakest|minimum|min|smallest).*atk|atk.*(lowest|weakest|minimum|min|smallest)",
            q_lower,
        )
    )
    def_high = bool(
        re.search(
            r"(highest|strongest|maximum|max|top).*def|def.*(highest|strongest|maximum|max|top)",
            q_lower,
        )
    )
    def_low = bool(
        re.search(
            r"(lowest|weakest|minimum|min|smallest).*def|def.*(lowest|weakest|minimum|min|smallest)",
            q_lower,
        )
    )

    # Add ATK/DEF to sort columns in order of mention
    atk_pos = q_lower.find("atk") if "atk" in q_lower else 9999
    def_pos = q_lower.find("def") if "def" in q_lower else 9999
    if atk_pos < def_pos:
        if atk_high:
            sort_cols.append("ATK")
            sort_dirs.append(False)
        elif atk_low:
            sort_cols.append("ATK")
            sort_dirs.append(True)
        if def_high:
            sort_cols.append("DEF")
            sort_dirs.append(False)
        elif def_low:
            sort_cols.append("DEF")
            sort_dirs.append(True)
    else:
        if def_high:
            sort_cols.append("DEF")
            sort_dirs.append(False)
        elif def_low:
            sort_cols.append("DEF")
            sort_dirs.append(True)
        if atk_high:
            sort_cols.append("ATK")
            sort_dirs.append(False)
        elif atk_low:
            sort_cols.append("ATK")
            sort_dirs.append(True)

    # Fallback to single-column logic if no multi detected
    if not sort_cols:
        if re.search(r"\bby\s+name\b|\balphabetical\b", q_lower):
            return ["Name"], [True]
        if re.search(
            r"\bby\s+def(?:ense|ence)?\b|\b(highest|lowest|strongest|weakest)\s+def(?:ense|ence)?\b",
            q_lower,
        ):
            return ["DEF"], [False]
        if re.search(
            r"\bby\s+atk\b|\bby\s+attack\b|\b(highest|lowest|strongest|weakest)\s+atk\b|\b(highest|lowest|strongest|weakest)\s+attack\b",
            q_lower,
        ):
            return ["ATK"], [False]
        if re.search(r"\batk\b|\battack\b", q_lower):
            return ["ATK"], [False]
        if re.search(r"\bdef(?:ense|ence)?\b", q_lower):
            return ["DEF"], [False]
        return ["ATK"], [False]
    return sort_cols, sort_dirs


def has_ranking_intent(question):
    """Detect whether the question asks for ranked/sorted results."""
    q_lower = question.lower()

    if re.search(
        r"\b(highest|maximum|max|best|strongest|top|lowest|smallest|weakest|minimum|min)\b",
        q_lower,
    ):
        return True

    if re.search(r"(?<!at\s)\bleast\b", q_lower):
        return True

    if re.search(r"\bby\s+(?:atk|attack|def|defense|defence|name)\b", q_lower):
        return True

    return False


def build_common_filters(question):
    """Build shared filters for fallback query patterns."""
    q_lower = question.lower()
    filters = []

    card_type_filter = extract_card_type_filter(question)
    if card_type_filter:
        filters.append(card_type_filter)

    primary_type_filter, primary_type = extract_primary_type_filter(question)
    if primary_type_filter:
        filters.append(primary_type_filter)

    level_link_filter = extract_link_or_level_filter(question, primary_type)
    if level_link_filter:
        filters.append(level_link_filter)

    # Multi-value attribute filter (e.g., 'DARK or LIGHT')
    attr_values = []
    for attr in ["earth", "fire", "water", "light", "dark", "divine", "wind"]:
        if re.search(rf"\b{attr}\b.*\bor\b.*", q_lower) or re.search(
            rf"\bor\b.*\b{attr}\b", q_lower
        ):
            attr_values.append(attr.upper())
    if not attr_values:
        for attr in ["earth", "fire", "water", "light", "dark", "divine", "wind"]:
            if attr in q_lower:
                attr_values.append(attr.upper())
    if attr_values:
        if len(attr_values) == 1:
            filters.append(f"(cards_df['Attribute'] == '{attr_values[0]}')")
        else:
            filters.append(f"(cards_df['Attribute'].isin({attr_values}))")

    # Multi-value primary type filter (e.g., 'Xyz or Fusion')
    type_map = {
        "link": "Link Monster",
        "xyz": "Xyz Monster",
        "synchro": "Synchro Monster",
        "fusion": "Fusion Monster",
        "ritual": "Ritual Monster",
        "effect": "Effect Monster",
        "normal": "Normal Monster",
    }
    type_values = []
    for key, val in type_map.items():
        if re.search(rf"\b{key}\b.*\bor\b.*", q_lower) or re.search(
            rf"\bor\b.*\b{key}\b", q_lower
        ):
            type_values.append(val)
    if not type_values:
        for key, val in type_map.items():
            if key in q_lower:
                type_values.append(val)
    if type_values:
        if len(type_values) == 1:
            filters.append(f"(cards_df['Primary type'] == '{type_values[0]}')")
        else:
            filters.append(f"(cards_df['Primary type'].isin({type_values}))")

    # Multi-value name contains filter (e.g., 'dragon or warrior'), but avoid matching ranking/stat phrases as name substrings if ranking/stat/ordinal intent is detected
    name_terms = []
    ranking_keywords = [
        "highest",
        "lowest",
        "strongest",
        "weakest",
        "maximum",
        "minimum",
        "max",
        "min",
        "top",
        "exactly",
        "between",
        "above",
        "below",
        "over",
        "under",
        "at least",
        "at most",
        "equal to",
        "count",
        "total",
        "amount",
        "atk",
        "def",
        "level",
        "rank",
        "link",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "1st",
        "2nd",
        "3rd",
        "4th",
        "5th",
        "6th",
        "7th",
        "8th",
        "9th",
        "10th",
    ]
    name_match = re.search(
        r"(?:name contains|name containing|name has|name with|contains|containing|has|with) ['\"]?([a-z0-9\-\s]+)['\"]?\s*or\s*['\"]?([a-z0-9\-\s]+)['\"]?",
        q_lower,
    )
    if name_match:
        name_terms = [name_match.group(1).strip(), name_match.group(2).strip()]
    else:
        # fallback to single term
        single_name = re.search(
            r"(?:name contains|name containing|name has|name with|contains|containing|has|with) ['\"]?([a-z0-9\-\s]+)['\"]?",
            q_lower,
        )
        if single_name:
            name_terms = [single_name.group(1).strip()]
    # Remove stat/ranking/ordinal phrases from name_terms if ranking/stat/ordinal intent is detected
    if any(kw in q_lower for kw in ranking_keywords):
        name_terms = [
            t for t in name_terms if not any(kw in t for kw in ranking_keywords)
        ]
    if name_terms:
        if len(name_terms) == 1:
            filters.append(
                f"(cards_df['Name'].str.contains('{name_terms[0]}', case=False, na=False))"
            )
        else:
            filters.append(
                f"(cards_df['Name'].str.contains('|'.join({name_terms}), case=False, na=False))"
            )

    pendulum_scale_filter = extract_pendulum_scale_filter(question)
    if pendulum_scale_filter:
        filters.append(pendulum_scale_filter)

    if "pendulum" in q_lower and not pendulum_scale_filter:
        filters.append("(cards_df['Pendulum Scale'].notna())")

    for stat_filter in extract_stat_filters(question):
        filters.append(stat_filter)

    if (
        re.search(r"\bmonsters?\b", q_lower)
        and primary_type is None
        and card_type_filter is None
    ):
        filters.append("(cards_df['Card type'] == 'Monster Card')")

    if re.search(r"\blevel\b", q_lower) and primary_type not in {
        "Link Monster",
        "Xyz Monster",
    }:
        filters.append("(cards_df['Primary type'] != 'Link Monster')")
        filters.append("(cards_df['Primary type'] != 'Xyz Monster')")

    # Add legality filter if requested or by default
    q_lower = question.lower()
    legality_filter = None
    if "legal" in q_lower or "not illegal" in q_lower or "allowed" in q_lower:
        # User specifies legality, check for format
        if "tcg" in q_lower and "ocg" in q_lower:
            legality_filter = "((cards_df['TCG status'].str.lower() == 'unlimited') | (cards_df['OCG status'].str.lower() == 'unlimited'))"
        elif "tcg" in q_lower:
            legality_filter = "(cards_df['TCG status'].str.lower() == 'unlimited')"
        elif "ocg" in q_lower:
            legality_filter = "(cards_df['OCG status'].str.lower() == 'unlimited')"
        else:
            # Default: legal in either
            legality_filter = "((cards_df['TCG status'].str.lower() == 'unlimited') | (cards_df['OCG status'].str.lower() == 'unlimited'))"
    else:
        # By default, skip cards illegal in both TCG and OCG
        legality_filter = "((cards_df['TCG status'].str.lower() == 'unlimited') | (cards_df['OCG status'].str.lower() == 'unlimited'))"
    if legality_filter:
        filters.append(legality_filter)

    # Skip joke/promotional cards by default unless user asks for them
    if not (
        "joke" in q_lower
        or "promo" in q_lower
        or "telephone card" in q_lower
        or "all cards" in q_lower
    ):
        # Exclude cards with extremely high ATK/DEF or known joke/promo names/pages
        joke_filter = "~cards_df['Name'].str.contains('telephone card|Yu-Gi-Oh!', case=False, na=False) & (cards_df['ATK'] < 20000) & (cards_df['DEF'] < 20000)"
        filters.append(joke_filter)

    deduped_filters = []
    for current_filter in filters:
        if current_filter not in deduped_filters:
            deduped_filters.append(current_filter)

    return deduped_filters


def build_fallback_query(question):
    """Deterministic fallback for common query patterns."""
    q_lower = question.lower()
    filters = build_common_filters(question)

    def apply_filters(base_expr):
        if not filters:
            return base_expr
        return f"cards_df[{ ' & '.join(filters) }]"

    filtered_expr = apply_filters("cards_df")
    requested_limit = extract_requested_limit(question)
    ranking_intent = has_ranking_intent(question)
    # Stat-agnostic: handle any combination of stats (ATK, DEF, Level, etc.), including mixed min/max and equality
    stat_map = {
        "atk": "ATK",
        "attack": "ATK",
        "def": "DEF",
        "defense": "DEF",
        "defence": "DEF",
        "level": "Level",
        "rank": "Level/Rank/Link",
        "link": "Level/Rank/Link",
    }
    # Detect mixed min/max queries (e.g., 'highest ATK but lowest DEF')
    max_stats = []
    min_stats = []
    for k, v in stat_map.items():
        if re.search(rf"(highest|strongest|max(imum)?|top) {k}", q_lower):
            if v not in max_stats:
                max_stats.append(v)
        if re.search(rf"(lowest|weakest|min(imum)?|smallest) {k}", q_lower):
            if v not in min_stats:
                min_stats.append(v)

    # Handle equality constraint: 'same ATK and DEF and highest value for both'
    if re.search(r"same atk and def", q_lower) and re.search(
        r"highest|maximum|max|top", q_lower
    ):
        # Find cards where ATK == DEF and both are maximal
        return f"result = {filtered_expr}[(cards_df['ATK'] == cards_df['DEF']) & (cards_df['ATK'] == {filtered_expr}['ATK'].max())]"

    # Handle mixed min/max (e.g., 'highest ATK but lowest DEF')
    if max_stats and min_stats:
        filter_expr = filtered_expr
        for stat in max_stats:
            filter_expr = (
                f"{filter_expr}[cards_df['{stat}'] == {filtered_expr}['{stat}'].max()]"
            )
        for stat in min_stats:
            filter_expr = (
                f"{filter_expr}[cards_df['{stat}'] == {filtered_expr}['{stat}'].min()]"
            )
        return f"result = {filter_expr}"
    # Handle multiple max
    if len(max_stats) > 1:
        filter_expr = filtered_expr
        for stat in max_stats:
            filter_expr = (
                f"{filter_expr}[cards_df['{stat}'] == {filtered_expr}['{stat}'].max()]"
            )
        return f"result = {filter_expr}"
    elif len(max_stats) == 1:
        stat = max_stats[0]
        return f"result = {filtered_expr}[cards_df['{stat}'] == {filtered_expr}['{stat}'].max()]"
    # Handle multiple min
    if len(min_stats) > 1:
        filter_expr = filtered_expr
        for stat in min_stats:
            filter_expr = (
                f"{filter_expr}[cards_df['{stat}'] == {filtered_expr}['{stat}'].min()]"
            )
        return f"result = {filter_expr}"
    elif len(min_stats) == 1:
        stat = min_stats[0]
        return f"result = {filtered_expr}[cards_df['{stat}'] == {filtered_expr}['{stat}'].min()]"
    else:
        sort_cols, sort_dirs = get_sort_preferences(question)

    # Ordinal ranking extraction (e.g., third strongest, second highest, etc.)
    ordinal_map = {
        "first": 1,
        "1st": 1,
        "one": 1,
        "second": 2,
        "2nd": 2,
        "two": 2,
        "third": 3,
        "3rd": 3,
        "three": 3,
        "fourth": 4,
        "4th": 4,
        "four": 4,
        "fifth": 5,
        "5th": 5,
        "five": 5,
        "sixth": 6,
        "6th": 6,
        "six": 6,
        "seventh": 7,
        "7th": 7,
        "seven": 7,
        "eighth": 8,
        "8th": 8,
        "eight": 8,
        "ninth": 9,
        "9th": 9,
        "nine": 9,
        "tenth": 10,
        "10th": 10,
        "ten": 10,
    }
    ordinal_n = None
    # Look for explicit ordinal (e.g., '12094th strongest', 'strongest 12094th')
    match_large_ordinal = re.search(
        r"(\d+)\s*(?:st|nd|rd|th)?\s*(strongest|highest|lowest|max|min|weakest|smallest)",
        q_lower,
    )
    match_large_ordinal_rev = re.search(
        r"(strongest|highest|lowest|max|min|weakest|smallest)\s*(\d+)\s*(?:st|nd|rd|th)?",
        q_lower,
    )
    if match_large_ordinal:
        ordinal_n = int(match_large_ordinal.group(1))
    elif match_large_ordinal_rev:
        ordinal_n = int(match_large_ordinal_rev.group(2))
    else:
        # Look for ordinal before or after ranking keywords (e.g., 'third strongest', 'strongest third')
        for word, n in ordinal_map.items():
            if re.search(
                rf"\b{word}\b.*\b(strongest|highest|lowest|max|min|weakest|smallest)\b",
                q_lower,
            ) or re.search(
                rf"\b(strongest|highest|lowest|max|min|weakest|smallest)\b.*\b{word}\b",
                q_lower,
            ):
                ordinal_n = n
                break
        # Fallback: look for ordinal anywhere if not found above
        if ordinal_n is None:
            for word, n in ordinal_map.items():
                if re.search(rf"\b{word}\b", q_lower):
                    ordinal_n = n
                    break

    def ranked_result_expr(limit, nth=None):
        # Multi-column sort
        if len(sort_cols) > 1:
            ascending = [not d for d in sort_dirs]  # True=asc, False=desc
            if nth is not None:
                return f"result = {filtered_expr}.sort_values({sort_cols}, ascending={ascending}).head({limit}).tail(1)"
            return f"result = {filtered_expr}.sort_values({sort_cols}, ascending={ascending}).head({limit})"
        sort_col = sort_cols[0]
        sort_descending = not sort_dirs[0]
        if sort_col == "Name":
            ascending = "True" if sort_descending else "False"
            if nth is not None:
                return f"result = {filtered_expr}.sort_values('Name', ascending={ascending}).head({limit}).tail(1)"
            return f"result = {filtered_expr}.sort_values('Name', ascending={ascending}).head({limit})"
        # Fix: always use .sort_values for ordinal queries, not .nlargest/.nsmallest, so we can get the Nth row after sorting
        if nth is not None:
            return f"result = {filtered_expr}.sort_values('{sort_col}', ascending={'False' if sort_descending else 'True'}).head({limit}).tail(1)"
        return f"result = {filtered_expr}.sort_values('{sort_col}', ascending={'False' if sort_descending else 'True'}).head({limit})"

    # PRIORITY 2: Count query: "how many", "count", "total"
    if any(word in q_lower for word in ["how many", "count", "total"]):
        if filters:
            filter_str = " & ".join(filters)
            return f"result = cards_df[{filter_str}].shape[0]"
        else:
            return "result = len(cards_df)"

    # PRIORITY 3: Explicit row count requests (show/list/find/give N) or ranking queries with explicit N.
    # If both ordinal_n and requested_limit are present, prefer ordinal_n for Nth (e.g., '3rd strongest'), else requested_limit for top N.
    if requested_limit is not None and ranking_intent:
        # If the query is asking for the Nth (e.g., '3rd strongest'), use ordinal_n as Nth, else use requested_limit for top N.
        if ordinal_n is not None:
            return ranked_result_expr(ordinal_n, nth=True)
        else:
            # Use requested_limit for .nlargest/.nsmallest
            return ranked_result_expr(requested_limit)
    elif requested_limit is not None:
        return f"result = {filtered_expr}.head({requested_limit})"

    # PRIORITY 4: Ordinal ranking queries (e.g., third strongest)
    if ordinal_n is not None and ranking_intent:
        return ranked_result_expr(ordinal_n, nth=True)

    # PRIORITY 5: Ranking query without explicit N defaults to top 1.
    if ranking_intent:
        return ranked_result_expr(1)

    # PRIORITY 6: Generic listing query without explicit count.
    if any(word in q_lower for word in ["show", "list", "find", "give"]):
        return f"result = {filtered_expr}.head(10)"

    return None


client = OpenAI(base_url=BASE_URL, api_key=get_api_key())


# Utility to get schema and prompt for any DataFrame
def get_schema_and_prompt(df):
    schema = ", ".join(df.columns)
    return schema, build_system_prompt(schema)


def generate_query(question, df, retries=8):
    # Try deterministic fallback first for common patterns.
    fallback = build_fallback_query(question)
    if fallback:
        exec_ok, exec_reason = dry_run_query(fallback, df)
        if exec_ok:
            return fallback

    last_reason = ""
    schema, system_prompt = get_schema_and_prompt(df)

    for attempt in range(1, retries + 1):
        user_prompt = question
        if last_reason:
            user_prompt += f"\n\nPrevious attempt failed because: {last_reason}. Return corrected code only."

        response = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            max_tokens=MAX_GENERATION_TOKENS,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        message = response.choices[0].message
        raw_text = message.content or getattr(message, "reasoning_content", "") or ""
        if isinstance(raw_text, list):
            raw_text = "\n".join(str(part) for part in raw_text)

        if not str(raw_text).strip():
            last_reason = "empty model content"
            if attempt < retries:
                time.sleep(0.4 * attempt)
            continue

        code = extract_code(raw_text)

        is_valid, reason = is_code_safe_and_complete(code)
        if not is_valid and "syntax error" in reason:
            repaired = salvage_code(code)
            if repaired != code:
                repaired_valid, repaired_reason = is_code_safe_and_complete(repaired)
                if repaired_valid:
                    repaired_exec_ok, repaired_exec_reason = dry_run_query(repaired, df)
                    if repaired_exec_ok:
                        return repaired
                    reason = repaired_exec_reason
                reason = repaired_reason

        if is_valid:
            exec_ok, exec_reason = dry_run_query(code, df)
            if exec_ok:
                return code
            reason = exec_reason

        last_reason = reason
        if attempt < retries:
            time.sleep(0.4 * attempt)

    raise RuntimeError(
        f"Model repeatedly produced unusable code. Last error: {last_reason}"
    )


def execute_query(code, df):
    is_valid, reason = is_code_safe_and_complete(code)
    if not is_valid:
        print("Blocked unsafe or invalid code:", reason)
        print("Generated code was:\n", code)
        return None

    local_vars = {"cards_df": df, "pd": pd}
    safe_globals = {"__builtins__": SAFE_BUILTINS}

    try:
        exec(code, safe_globals, local_vars)
        result = normalize_result(local_vars.get("result"))
        if result is None:
            print("Could not convert 'result' to a DataFrame.")
            return None
        return result
    except Exception as exc:
        print("Execution error:", exc)
        print("Generated code was:\n", code)
        return None


def explain_result(question, result, df=None):
    result_df = normalize_result(result)
    if result_df is None or len(result_df) == 0:
        return "No explanation available because the result could not be normalized."

    # Enhanced: Pluralize and list all top cards if multiple
    ranking_keywords = [
        "highest",
        "maximum",
        "max",
        "best",
        "strongest",
        "top",
        "lowest",
        "smallest",
        "weakest",
        "minimum",
        "min",
    ]
    ranking_intent = any(kw in question.lower() for kw in ranking_keywords)

    if ranking_intent and len(result_df) >= 1:
        q_lower = question.lower()
        # Stat-agnostic: find all stat keywords requested
        stat_map = {
            "atk": "ATK",
            "attack": "ATK",
            "def": "DEF",
            "defense": "DEF",
            "defence": "DEF",
            "level": "Level",
            "rank": "Level/Rank/Link",
            "link": "Level/Rank/Link",
        }
        stats_requested = []
        for k, v in stat_map.items():
            if re.search(
                rf"highest {k}|strongest {k}|maximum {k}|max {k}|top {k}", q_lower
            ):
                if v not in stats_requested:
                    stats_requested.append(v)
        if len(result_df) == 1:
            top_row = result_df.iloc[0]
            name = top_row.get("Name", "Unknown")
            stat_str = ""
            if stats_requested:
                stat_str = " with " + ", ".join(
                    f"{stat} {top_row.get(stat, '?')}" for stat in stats_requested
                )
            primary_type = top_row.get("Primary type", "?")
            level = top_row.get("Level/Rank/Link", "?")
            return f"The strongest {primary_type} (Level/Rank/Link {level}) is {name}{stat_str}."
        else:
            names = result_df["Name"].tolist()
            name_list = ", ".join(str(n) for n in names)
            stat_vals = []
            for stat in stats_requested:
                val = result_df[stat].iloc[0] if stat in result_df else "?"
                stat_vals.append(f"{stat} {val}")
            stat_str = f" ({', '.join(stat_vals)})" if stat_vals else ""
            return (
                f"The strongest monsters are: {name_list}{stat_str}. "
                f"There are {len(result_df)} monsters tied for this value."
            )

    table_preview = result_df.head(20).to_string(index=False)
    prompt = f"""
Question: {question}

Rows returned: {len(result_df)}

Result sample (first 20 rows):
{table_preview}

Explain the answer briefly and clearly for a Yu-Gi-Oh player.
""".strip()

    for attempt in range(1, 3):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                temperature=0.2,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            explanation = completion.choices[0].message.content or ""
            if explanation.strip():
                return explanation.strip()
            elif attempt == 1:
                time.sleep(0.5)
                continue
        except Exception as exc:
            if attempt < 2:
                time.sleep(0.5)
                continue
            return f"Failed to generate explanation: {exc}"

    return "Could not generate a detailed explanation (model returned empty response)."


def run_question(question, df):
    import sys

    is_streamlit = "streamlit" in sys.modules

    if not is_streamlit:
        print(f"\nQuestion: {question}")

    try:
        code = generate_query(question, df)
    except Exception as exc:
        if not is_streamlit:
            print("\nFailed to generate a valid query:", exc)
        return None

    if not is_streamlit:
        print("\nGenerated pandas query:\n", code)

    result = execute_query(code, df)
    if result is None or len(result) == 0:
        if not is_streamlit:
            print("\nNo results found.")
        return None

    if not is_streamlit:
        print("\nQuery result (top 10 rows):\n")
        print(result.head(10))

    explanation = explain_result(question, result, df)
    if not is_streamlit:
        print("\nAnswer:\n")
        print(explanation)
        return explanation
    else:
        return explanation, result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Yu-Gi-Oh QA assistant using yugiquery data"
    )
    parser.add_argument(
        "question_words",
        nargs="*",
        help="Optional question as positional text. Example: python AI.py which ritual monster has highest atk?",
    )
    parser.add_argument(
        "-q",
        "--question",
        dest="questions",
        action="append",
        default=[],
        help="Question text. Can be repeated for multiple questions.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("Yu-Gi-Oh QA assistant using yugiquery data")

    # Load the Yu-Gi-Oh card data for CLI use
    cards_df = load_cards_data()

    cli_questions = list(args.questions)
    if args.question_words:
        cli_questions.insert(0, " ".join(args.question_words).strip())

    if cli_questions:
        for question in cli_questions:
            if question:
                run_question(question, cards_df)
        return

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            print("Please enter a question.")
            continue
        run_question(question, cards_df)


if __name__ == "__main__":
    main()
