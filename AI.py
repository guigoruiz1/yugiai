from openai import OpenAI
import argparse
import json
import itertools
import sys
import threading
import time

import pandas as pd
import dotenv
import yugiquery as yq


# ============================================================
# Configuration
# ============================================================

# MODEL = "moonshotai/kimi-k3"
MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
BASE_URL = "https://integrate.api.nvidia.com/v1"

MAX_RETRIES = 4
RETRY_DELAYS = [5, 15, 30, 60]

client = OpenAI(
    base_url=BASE_URL,
    api_key=dotenv.get_key("key.env", "API_KEY"),
)


# ============================================================
# Dataset
# ============================================================


def load_cards_data():
    df, _ = yq.load_latest("cards")

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("Failed to load Cards dataset.")

    required = [
        "Name",
        "Card type",
        "Primary type",
        "Secondary type",
        "Monster type",
        "Attribute",
        "ATK",
        "DEF",
        "Level/Rank/Link",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    df = df.copy()

    # Preserve the original values in numeric columns, including
    # literal "?" values. Numeric operations coerce these columns
    # temporarily when needed.
    for column in df.columns:
        if df[column].dtype == "object":
            df[column] = (
                df[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    df["Attribute"] = (
        df["Attribute"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    return df


# ============================================================
# Query schema
# ============================================================

CARD_COLUMNS = [
    "Name",
    "Card type",
    "Primary type",
    "Secondary type",
    "Monster type",
    "Attribute",
    "ATK",
    "DEF",
    "Level/Rank/Link",
]

NUMERIC_COLUMNS = [
    "ATK",
    "DEF",
    "Level/Rank/Link",
]

FILTER_OPERATORS = [
    "equals",
    "not_equals",
    "contains",
    "not_contains",
    "greater_than",
    "greater_or_equal",
    "less_than",
    "less_or_equal",
    "between",
    "in",
    "not_in",
]


QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "query_cards",
        "description": (
            "Query the Yu-Gi-Oh card dataset. "
            "Use filters for conditions, rank for strongest/weakest "
            "or top/bottom questions, and aggregation for statistics "
            "such as averages and counts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filters": {
                    "type": "array",
                    "description": "Conditions that cards must satisfy.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {
                                "type": "string",
                                "enum": CARD_COLUMNS,
                                "description": (
                                    "Exact dataset column name. "
                                    "Map the meaning of the user's condition "
                                    "to the appropriate column."
                                ),
                            },
                            "operator": {
                                "type": "string",
                                "enum": FILTER_OPERATORS,
                                "description": (
                                    "Comparison operator. "
                                    "equals/not_equals use one scalar value. "
                                    "in/not_in use a list of values. "
                                    "between uses exactly two values."
                                ),
                            },
                            "value": {
                                "description": (
                                    "Value to compare against. "
                                    "For equals, not_equals, contains, "
                                    "not_contains and numeric comparisons, "
                                    "use one scalar value. "
                                    "For between, use exactly two values. "
                                    "For in/not_in, use a list of values."
                                ),
                            },
                        },
                        "required": ["column", "operator", "value"],
                        "additionalProperties": False,
                    },
                },
                "rank": {
                    "type": ["object", "null"],
                    "description": (
                        "Rank cards when the question asks for highest, "
                        "lowest, strongest, weakest, top N or bottom N. "
                        "Use null when ranking is not requested."
                    ),
                    "properties": {
                        "column": {
                            "type": "string",
                            "enum": NUMERIC_COLUMNS,
                            "description": "Numerical column to rank by.",
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["asc", "desc"],
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                        },
                    },
                    "required": ["column", "direction", "limit"],
                    "additionalProperties": False,
                },
                "aggregation": {
                    "type": ["object", "null"],
                    "description": (
                        "Calculate a statistic such as an average, total, "
                        "minimum, maximum or count. "
                        "Use null when no statistic is requested. "
                        "When aggregation is used, select MUST be an empty "
                        "list because aggregation changes the result shape."
                    ),
                    "properties": {
                        "column": {
                            "type": ["string", "null"],
                            "enum": NUMERIC_COLUMNS + [None],
                            "description": (
                                "Numerical column to aggregate. "
                                "For count, use null."
                            ),
                        },
                        "function": {
                            "type": "string",
                            "enum": [
                                "count",
                                "sum",
                                "mean",
                                "median",
                                "min",
                                "max",
                            ],
                        },
                        "group_by": {
                            "type": "array",
                            "description": (
                                "Columns to group by. "
                                "Empty for one overall value."
                            ),
                            "items": {
                                "type": "string",
                                "enum": CARD_COLUMNS,
                            },
                        },
                    },
                    "required": ["column", "function", "group_by"],
                    "additionalProperties": False,
                },
                "select": {
                    "type": "array",
                    "description": (
                        "Actual dataset columns to return from an "
                        "unaggregated card query. "
                        "When aggregation is used, this MUST be []. "
                        "Never use wildcards, expressions or patterns."
                    ),
                    "items": {
                        "type": "string",
                        "enum": CARD_COLUMNS,
                    },
                },
                "limit": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "description": (
                        "Limit the final number of rows. "
                        "Use null when no additional limit is needed."
                    ),
                },
            },
            "required": [
                "filters",
                "rank",
                "aggregation",
                "select",
                "limit",
            ],
            "additionalProperties": False,
        },
    },
}


# ============================================================
# System prompt
# ============================================================


def build_system_prompt() -> str:
    return """
You are a query planner for a Yu-Gi-Oh! card database.

Translate the user's question into exactly one structured query using
the provided tool. Do not answer the question or explain your reasoning.
Return only the tool call.

============================================================
SCHEMA
============================================================

Use these dataset fields exactly:

- Name: card name
- Card type: broad card category, with values such as Monster Card,
  Spell Card, Trap Card
- Primary type: primary subtype, with values such as Effect Monster,
  Normal Monster, Fusion Monster, Synchro Monster, Xyz Monster,
  Link Monster, Ritual Monster
- Secondary type: additional subtype, e.g. Flip, Gemini, Union
- Monster type: monster species/type, e.g. Dragon, Warrior, Spellcaster,
  Machine, Zombie
- Attribute: monster attribute, e.g. DARK, LIGHT, FIRE, WATER, EARTH,
  WIND, DIVINE
- ATK: attack points
- DEF: defence points
- Level/Rank/Link: the numeric Level, Rank, or Link rating

Level/Rank/Link is one column but has different meanings:

- Xyz monsters -> Rank
- Link monsters -> Link rating
- other monsters -> Level

Use Primary type when needed to distinguish these meanings.

Examples:

- "Rank 4 Xyz monster" ->
  Primary type = "Xyz Monster" AND Level/Rank/Link = 4
- "Link-2" ->
  Primary type = "Link Monster" AND Level/Rank/Link = 2
- "Level 4" ->
  Level/Rank/Link = 4

============================================================
SEMANTICS
============================================================

Map each condition to the field representing its meaning.

- "monster" as a broad category -> Card type = "Monster Card"
- monster species/type such as Dragon, Warrior, Spellcaster, Machine,
  or Zombie -> Monster type
- attribute such as DARK, LIGHT, FIRE, WATER, EARTH, WIND, or DIVINE ->
  Attribute
- primary subtype such as Effect Monster, Normal Monster, Fusion Monster,
  Synchro Monster, Xyz Monster, Link Monster, or Ritual Monster ->
  Primary type
- additional subtype such as Flip, Gemini, or Union -> Secondary type

These categories are distinct. A value that is itself a Primary type
must always use Primary type, even when it contains the word "Monster".

Examples:

- "Dragon monster" -> Monster type = "Dragon"
- "Warrior monster" -> Monster type = "Warrior"
- "Spellcaster monster" -> Monster type = "Spellcaster"
- "Effect monster" -> Primary type = "Effect Monster"
- "Normal monster" -> Primary type = "Normal Monster"
- "Fusion monster" -> Primary type = "Fusion Monster"
- "Synchro monster" -> Primary type = "Synchro Monster"
- "Xyz monster" -> Primary type = "Xyz Monster"
- "Link monster" -> Primary type = "Link Monster"
- "Ritual monster" -> Primary type = "Ritual Monster"

Do not map "Effect Monster", "Normal Monster", "Fusion Monster",
"Synchro Monster", "Xyz Monster", "Link Monster", or "Ritual Monster"
to Monster type. These are Primary type values.

Do not confuse the word "monster" with Monster type. The complete
term determines the field. For example, "Dragon monster" means
Monster type = "Dragon", while "Fusion monster" means
Primary type = "Fusion Monster".

Do not infer a field from the word "monster" alone. Determine the
field from the complete term describing the monster.

Every explicit condition in the user's question must be represented
in the query. Never omit a condition because the query also contains
a ranking, aggregation, or other condition.

Do not add filters that were not requested. Do not add redundant
filters implied by another condition. For example, "Effect Monster"
does not require an additional Card type = "Monster Card" filter.

Named categorical values are exact dataset values and must use equals.
Preserve the dataset's capitalization and spelling exactly. Use
contains only when the user explicitly asks for partial text matching.

============================================================
UNKNOWN AND "?" VALUES
============================================================

The dataset may contain the literal value "?" in any column, including
numeric columns such as ATK, DEF, and Level/Rank/Link.

"?" is a real dataset value meaning that the value is unknown,
unavailable, or represented as "?". It is NOT a request to discard
the row.

When the user explicitly asks for cards whose value is "?",
filter using equality against the literal string "?".

Examples:

- "monsters with ? ATK" ->
  ATK equals "?"
- "cards with unknown DEF" ->
  DEF equals "?"
- "how many monsters have ? ATK" ->
  filters include ATK equals "?"
  and aggregation.function = count
- "cards with ATK of ? or 0" ->
  ATK in ["?", 0]

Do not replace "?" with null, NaN, an empty string, zero, or any
other value.

For numeric comparisons, ranking, and numeric aggregations, "?"
cannot be interpreted as a number and should therefore be excluded
from that numeric operation.

============================================================
NUMERIC CONDITIONS
============================================================

Use:

- ATK for attack strength
- DEF for defence strength
- Level/Rank/Link for Level, Rank, or Link comparisons

A numeric condition must be applied to the field named or implied by
the number, never to a categorical field.

For example:
"FIRE monsters with between 1000 and 2000 ATK" ->
Attribute = "FIRE" AND ATK between [1000, 2000].

Never apply numeric operators to Attribute, Monster type, Primary type,
Secondary type, or Card type.

A number explicitly attached to Level, Rank, or Link is an equality
condition unless the user explicitly specifies a comparison or range.

Examples:

- "at least 2500 ATK" -> ATK greater_or_equal 2500
- "less than 2000 DEF" -> DEF less_than 2000
- "between 1000 and 2000 ATK" -> ATK between [1000, 2000]
- "Level 4" -> Level/Rank/Link equals 4

Operators:

- equals, not_equals, contains, not_contains,
  greater_than, greater_or_equal, less_than, less_or_equal
  -> scalar value
- between -> exactly two values
- in, not_in -> list of values

For categorical conditions, use equals for one value and in/not_in
only when the user specifies multiple categorical values.

============================================================
RANKING
============================================================

"strongest", "highest", or "best" without another specified statistic
means highest ATK.

"weakest", "lowest", or "worst" without another specified statistic
means lowest ATK.

For ranking:

- highest/top/strongest -> descending
- lowest/bottom/weakest -> ascending

"top N", "N strongest", "N weakest", etc. use rank.limit = N.

The rank limit and final limit are different:

- rank.limit = the requested ranking threshold
- limit = an independent final row cap

Do not set limit merely because the user asks for a ranking.
For "top N" or "N strongest", use rank.limit = N and limit = null.

Ranking is tie-aware: if multiple rows are tied at the cutoff rank,
return all rows sharing that cutoff value.

Values that are "?" cannot participate in numeric ranking and should
be excluded from the ranking.

Example:
"What card has the highest ATK?" ->
rank.column = ATK, rank.direction = desc, rank.limit = 1,
limit = null.

============================================================
AGGREGATION AND SELECTION
============================================================

For "how many", use:

- aggregation.function = count
- aggregation.column = null
- select = []

Count counts matching rows, including rows whose numeric fields
contain "?". A count query should only exclude such rows if the user
explicitly filters them out.

For average/mean, sum, median, minimum, or maximum, aggregate the
requested numeric column. Literal "?" values cannot participate in
these numeric calculations and are ignored by the numeric operation.

Do not use aggregation when returning individual cards.

For unaggregated queries, select the fields needed to answer the
question. For ranked card queries, normally include Name and the
ranking column.

============================================================
OUTPUT
============================================================

Use only fields from the schema above.

Preserve every explicit condition from the user's question.
Do not invent conditions.
Do not omit conditions.
Do not use approximate or alternative categorical values.

The query is interpreted as:

filters -> ranking -> aggregation -> selection -> final limit

Return exactly one structured query through the tool.
""".strip()


# ============================================================
# Query validation
# ============================================================

AGGREGATIONS = {
    "count",
    "sum",
    "mean",
    "median",
    "min",
    "max",
}


def validate_query(query, df):
    if not isinstance(query, dict):
        raise ValueError("Query must be an object.")

    columns = set(df.columns)

    filters = query.get("filters", [])

    if not isinstance(filters, list):
        raise ValueError("filters must be a list.")

    for item in filters:
        if not isinstance(item, dict):
            raise ValueError("Each filter must be an object.")

        column = item.get("column")
        operator = item.get("operator")

        if column not in columns:
            raise ValueError(f"Unknown filter column: {column}")

        if operator not in FILTER_OPERATORS:
            raise ValueError(f"Unknown filter operator: {operator}")

        if "value" not in item:
            raise ValueError("Filter is missing value.")

        value = item["value"]

        if operator in {
            "equals",
            "not_equals",
            "contains",
            "not_contains",
            "greater_than",
            "greater_or_equal",
            "less_than",
            "less_or_equal",
        }:
            if isinstance(value, list):
                raise ValueError(
                    f"{operator} requires a scalar value, "
                    "not a list."
                )

        if operator == "between":
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError(
                    "between requires exactly two values."
                )

        if operator in {"in", "not_in"}:
            if not isinstance(value, list):
                raise ValueError(
                    f"{operator} requires a list."
                )

    rank = query.get("rank")

    if rank is not None:
        if not isinstance(rank, dict):
            raise ValueError("rank must be an object.")

        if rank.get("column") not in columns:
            raise ValueError(
                f"Unknown ranking column: {rank.get('column')}"
            )

        if rank.get("direction") not in {"asc", "desc"}:
            raise ValueError(
                "rank direction must be asc or desc."
            )

        if (
            not isinstance(rank.get("limit"), int)
            or isinstance(rank.get("limit"), bool)
            or rank["limit"] <= 0
        ):
            raise ValueError(
                "rank limit must be a positive integer."
            )

    aggregation = query.get("aggregation")

    if aggregation is not None:
        if not isinstance(aggregation, dict):
            raise ValueError(
                "aggregation must be an object."
            )

        function = aggregation.get("function")

        if function not in AGGREGATIONS:
            raise ValueError(
                f"Unknown aggregation: {function}"
            )

        column = aggregation.get("column")

        if function == "count":
            if column is not None:
                raise ValueError(
                    "Count aggregation must use column=null."
                )
        elif column not in columns:
            raise ValueError(
                f"Unknown aggregation column: {column}"
            )

        group_by = aggregation.get("group_by")

        if not isinstance(group_by, list):
            raise ValueError(
                "group_by must be a list."
            )

        for group_column in group_by:
            if group_column not in columns:
                raise ValueError(
                    f"Unknown group_by column: {group_column}"
                )

        # Aggregation changes the result shape. The executor currently
        # returns the aggregation result directly, so individual dataset
        # columns cannot be selected afterwards.
        select = query.get("select")

        if select != []:
            raise ValueError(
                "select must be [] when aggregation is used."
            )

    select = query.get("select")

    if not isinstance(select, list):
        raise ValueError("select must be a list.")

    for column in select:
        if column not in columns:
            raise ValueError(
                f"Unknown selected column: {column}"
            )

    limit = query.get("limit")

    if limit is not None:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            raise ValueError(
                "limit must be a positive integer."
            )

    return query


# ============================================================
# Dashboard query
# ============================================================


def build_dashboard_query(query, df):
    """
    Build the query used to determine which underlying dataset rows
    should be displayed in the dashboard.

    The AI query may contain aggregation and column selection because
    those operations are useful for answering the question. They are
    not appropriate for the dashboard's row-level display.

    The dashboard therefore keeps:

    - filters
    - ranking
    - final limit

    and removes:

    - aggregation
    - select
    """

    dashboard_query = {
        "filters": [item.copy() for item in query["filters"]],
        "rank": (
            query["rank"].copy()
            if query["rank"] is not None
            else None
        ),
        "aggregation": None,
        "select": [],
        "limit": query["limit"],
    }

    return validate_query(
        dashboard_query,
        df,
    )


# ============================================================
# Numeric helpers
# ============================================================


def numeric_series(series):
    """
    Return a temporary numeric representation of a series.

    Literal values such as "?" are preserved in the original dataframe
    but become NaN here so that they do not participate in numeric
    comparisons, ranking, or aggregation.
    """

    return pd.to_numeric(
        series,
        errors="coerce",
    )


# ============================================================
# Query execution
# ============================================================


def apply_filter(df, item):
    column = item["column"]
    operator = item["operator"]
    value = item["value"]
    series = df[column]

    # Numeric columns are stored in their original form so that literal
    # "?" values are preserved. For numeric equality and membership
    # filters, compare through a temporary numeric representation.
    #
    # Literal "?" remains a real value and is handled explicitly.
    if column in NUMERIC_COLUMNS:
        numeric = numeric_series(series)

        if operator == "equals":
            if value == "?":
                mask = series == "?"
            else:
                mask = numeric == value

        elif operator == "not_equals":
            if value == "?":
                mask = series != "?"
            else:
                mask = numeric.notna() & (numeric != value)

        elif operator == "in":
            numeric_values = [
                item
                for item in value
                if item != "?"
            ]

            mask = numeric.isin(numeric_values)

            if "?" in value:
                mask = mask | (series == "?")

        elif operator == "not_in":
            numeric_values = [
                item
                for item in value
                if item != "?"
            ]

            mask = numeric.notna() & ~numeric.isin(
                numeric_values
            )

            if "?" in value:
                mask = mask & (series != "?")

        elif operator == "contains":
            mask = series.astype(str).str.contains(
                str(value),
                case=False,
                na=False,
            )

        elif operator == "not_contains":
            mask = ~series.astype(str).str.contains(
                str(value),
                case=False,
                na=False,
            )

        elif operator in {
            "greater_than",
            "greater_or_equal",
            "less_than",
            "less_or_equal",
            "between",
        }:
            if operator == "greater_than":
                mask = numeric > value

            elif operator == "greater_or_equal":
                mask = numeric >= value

            elif operator == "less_than":
                mask = numeric < value

            elif operator == "less_or_equal":
                mask = numeric <= value

            else:
                lower, upper = value
                mask = numeric.between(
                    lower,
                    upper,
                )

        else:
            raise ValueError(
                f"Unsupported filter operator: {operator}"
            )

        return df.loc[mask].copy()

    if operator == "equals":
        mask = series == value

    elif operator == "not_equals":
        mask = series != value

    elif operator == "contains":
        mask = series.astype(str).str.contains(
            str(value),
            case=False,
            na=False,
        )

    elif operator == "not_contains":
        mask = ~series.astype(str).str.contains(
            str(value),
            case=False,
            na=False,
        )

    elif operator in {
        "greater_than",
        "greater_or_equal",
        "less_than",
        "less_or_equal",
        "between",
    }:
        numeric = numeric_series(series)

        if operator == "greater_than":
            mask = numeric > value

        elif operator == "greater_or_equal":
            mask = numeric >= value

        elif operator == "less_than":
            mask = numeric < value

        elif operator == "less_or_equal":
            mask = numeric <= value

        else:
            lower, upper = value
            mask = numeric.between(
                lower,
                upper,
            )

    elif operator == "in":
        mask = series.isin(value)

    elif operator == "not_in":
        mask = ~series.isin(value)

    else:
        raise ValueError(
            f"Unsupported filter operator: {operator}"
        )

    return df.loc[mask].copy()


def apply_rank(df, rank):
    column = rank["column"]
    direction = rank["direction"]
    limit = rank["limit"]

    numeric = numeric_series(df[column])

    # Keep the original dataframe values, but use the temporary
    # numeric representation for determining which rows can be ranked.
    ranked = df.loc[numeric.notna()].copy()
    ranked["_query_numeric_rank"] = numeric.loc[numeric.notna()]

    if ranked.empty:
        return ranked.drop(
            columns=["_query_numeric_rank"],
            errors="ignore",
        )

    ascending = direction == "asc"

    ranked = ranked.sort_values(
        by="_query_numeric_rank",
        ascending=ascending,
        kind="mergesort",
    )

    cutoff = ranked.iloc[
        min(limit, len(ranked)) - 1
    ]["_query_numeric_rank"]

    if ascending:
        ranked = ranked[
            ranked["_query_numeric_rank"] <= cutoff
        ]
    else:
        ranked = ranked[
            ranked["_query_numeric_rank"] >= cutoff
        ]

    ranked = ranked.drop(
        columns=["_query_numeric_rank"]
    )

    return ranked.reset_index(drop=True)


def apply_aggregation(df, aggregation):
    function = aggregation["function"]
    column = aggregation.get("column")
    group_by = aggregation["group_by"]

    if group_by:
        if function == "count":
            return (
                df.groupby(
                    group_by,
                    dropna=False,
                )
                .size()
                .reset_index(name="count")
            )

        numeric = numeric_series(df[column])

        aggregation_df = df.copy()
        aggregation_df[column] = numeric

        return (
            aggregation_df.groupby(
                group_by,
                dropna=False,
            )[column]
            .agg(function)
            .reset_index()
        )

    if function == "count":
        return pd.DataFrame(
            {
                "count": [len(df)],
            }
        )

    numeric = numeric_series(df[column])

    value = getattr(
        numeric,
        function,
    )()

    return pd.DataFrame(
        {
            column: [value],
        }
    )


def execute_query(query, df):
    result = df.copy()

    for item in query["filters"]:
        result = apply_filter(
            result,
            item,
        )

    if query["rank"] is not None:
        result = apply_rank(
            result,
            query["rank"],
        )

    if query["aggregation"] is not None:
        result = apply_aggregation(
            result,
            query["aggregation"],
        )

    if query["select"]:
        missing = [
            column
            for column in query["select"]
            if column not in result.columns
        ]

        if missing:
            raise ValueError(
                "Selected columns are not available after "
                f"query operations: {missing}"
            )

        result = result[query["select"]].copy()

    if query["limit"] is not None:
        result = result.head(
            query["limit"]
        ).copy()

    return result.reset_index(
        drop=True
    )


# ============================================================
# Terminal spinner
# ============================================================


class Spinner:
    def __init__(self, message="Thinking"):
        self.message = message
        self.running = False
        self.thread = None

    def _run(self):
        frames = itertools.cycle(
            ["◐", "◓", "◑", "◒"]
        )

        while self.running:
            frame = next(frames)

            sys.stdout.write(
                f"\r{self.message} {frame}"
            )
            sys.stdout.flush()

            time.sleep(0.12)

    def start(self):
        self.running = True

        self.thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        self.thread.start()

    def stop(self):
        self.running = False

        if self.thread is not None:
            self.thread.join()

        sys.stdout.write(
            "\r" + " " * 40 + "\r"
        )
        sys.stdout.flush()


# ============================================================
# LLM query generation
# ============================================================


def generate_query(question, df):
    for attempt in range(MAX_RETRIES + 1):
        spinner = Spinner("Thinking")
        spinner.start()

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": build_system_prompt(),
                    },
                    {
                        "role": "user",
                        "content": question,
                    },
                ],
                tools=[QUERY_TOOL],
                tool_choice={
                    "type": "function",
                    "function": {
                        "name": "query_cards",
                    },
                },
                temperature=0,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    }
                },
            )

        except Exception as exc:
            status_code = getattr(
                exc,
                "status_code",
                None,
            )

            if status_code != 429:
                raise

            if attempt >= MAX_RETRIES:
                raise RuntimeError(
                    "NVIDIA API rate limit persisted after "
                    f"{MAX_RETRIES} retries."
                ) from exc

            delay = RETRY_DELAYS[attempt]

            print(
                f"Rate limited by NVIDIA. "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)
            continue

        finally:
            spinner.stop()

        if response.usage:
            print(
                "\nUsage: "
                f"{response.usage.prompt_tokens:,} input, "
                f"{response.usage.completion_tokens:,} output, "
                f"{response.usage.total_tokens:,} total"
            )

        message = response.choices[0].message

        if not message.tool_calls:
            raise ValueError(
                "Model did not produce a query."
            )

        tool_call = message.tool_calls[0]

        if tool_call.function.name != "query_cards":
            raise ValueError(
                f"Unexpected tool: {tool_call.function.name}"
            )

        try:
            query = json.loads(
                tool_call.function.arguments
            )

        except json.JSONDecodeError as exc:
            raise ValueError(
                "Model returned invalid tool arguments: "
                f"{exc}"
            ) from exc

        return validate_query(
            query,
            df,
        )

    raise RuntimeError(
        "Unexpected retry state."
    )


# ============================================================
# Answer formatting
# ============================================================


def format_number(value):
    if pd.isna(value):
        return "unknown"

    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))

        return f"{value:g}"

    return str(value)


def format_names(names):
    names = list(names)

    if len(names) == 1:
        return names[0]

    if len(names) == 2:
        return f"{names[0]} and {names[1]}"

    return ", ".join(names[:-1]) + f", and {names[-1]}"


def format_answer(query, result):
    if result.empty:
        return "No matching cards were found."

    aggregation = query["aggregation"]
    rank = query["rank"]

    if aggregation:
        function = aggregation["function"]
        column = aggregation["column"]
        group_by = aggregation["group_by"]

        if function == "count":
            if group_by:
                parts = []

                for _, row in result.iterrows():
                    label = " / ".join(
                        str(row[column])
                        for column in group_by
                    )

                    parts.append(
                        f"{label}: {int(row['count']):,}"
                    )

                return "; ".join(parts) + "."

            return (
                f"There are "
                f"{int(result.iloc[0]['count']):,} "
                "matching cards."
            )

        labels = {
            "mean": "average",
            "median": "median",
            "sum": "total",
            "min": "minimum",
            "max": "maximum",
        }

        label = labels.get(
            function,
            function,
        )

        if group_by:
            parts = []

            for _, row in result.iterrows():
                group = " / ".join(
                    str(row[column_name])
                    for column_name in group_by
                )

                parts.append(
                    f"{group}: "
                    f"{format_number(row[column])}"
                )

            return (
                f"The {label} {column} by "
                f"{', '.join(group_by)} is: "
                + "; ".join(parts)
                + "."
            )

        value = result.iloc[0][column]

        return (
            f"The {label} {column} is "
            f"{format_number(value)}."
        )

    if rank:
        column = rank["column"]
        direction = rank["direction"]

        adjective = (
            "highest"
            if direction == "desc"
            else "lowest"
        )

        if "Name" in result.columns:
            names = result["Name"].tolist()
            values = result[column].tolist()

            if len(names) == 1:
                return (
                    f"{names[0]} has the {adjective} "
                    f"{column}, at "
                    f"{format_number(values[0])}."
                )

            value_groups = []

            for value, group in result.groupby(
                column,
                sort=False,
                dropna=False,
            ):
                value_groups.append(
                    (
                        format_number(value),
                        group["Name"].tolist(),
                    )
                )

            parts = [
                f"{format_names(names)} at {value}"
                for value, names in value_groups
            ]

            return (
                f"The cards with the {adjective} "
                f"{column} are: "
                + "; ".join(parts)
                + "."
            )

    if "Name" in result.columns:
        if len(result) == 1:
            row = result.iloc[0]

            details = [
                f"{column}: "
                f"{format_number(row[column])}"
                for column in result.columns
                if column != "Name"
            ]

            if details:
                return (
                    f"{row['Name']}: "
                    + ", ".join(details)
                    + "."
                )

            return str(row["Name"])

        names = result["Name"].tolist()

        if len(names) <= 10:
            return (
                "Matching cards: "
                + format_names(names)
                + "."
            )

        return (
            f"Found {len(names):,} matching cards. "
            f"The first 10 are: "
            f"{format_names(names[:10])}."
        )

    return result.to_string(
        index=False
    )


# ============================================================
# CLI
# ============================================================


def run_question(question, df):
    print(f"\nQuestion: {question}")

    query = generate_query(
        question,
        df,
    )

    print("\nQuery:")
    print(
        json.dumps(
            query,
            indent=2,
        )
    )

    result = execute_query(
        query,
        df,
    )

    print("\nResult:")

    if result.empty:
        print("(empty)")
    else:
        print(
            result.to_string(
                index=False
            )
        )

    answer = format_answer(
        query,
        result,
    )

    dashboard_query = build_dashboard_query(
        query,
        df,
    )

    print("\nDashboard query:")
    print(
        json.dumps(
            dashboard_query,
            indent=2,
        )
    )

    print("\nAnswer:")
    print(answer)

    return {
        "question": question,
        "query": query,
        "result": result,
        "answer": answer,
        "dashboard_query": dashboard_query,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Yu-Gi-Oh QA assistant using "
            "yugiquery data"
        )
    )

    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask",
    )

    parser.add_argument(
        "--batch",
        nargs="+",
        metavar="QUESTION",
        help="Run multiple questions in sequence",
    )

    parser.add_argument(
        "--batch-delay",
        type=float,
        default=3.0,
        metavar="SECONDS",
        help=(
            "Delay between batch questions "
            "(default: 3 seconds)"
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print(
        "Yu-Gi-Oh QA assistant using "
        "yugiquery data"
    )

    df = load_cards_data()

    print(
        f"Cards data loaded: {len(df):,} cards"
    )

    if args.batch:
        print(
            f"\nRunning {len(args.batch)} questions..."
        )

        if args.batch_delay > 0:
            print(
                f"Batch delay: "
                f"{args.batch_delay:g} seconds"
            )

        for number, question in enumerate(
            args.batch,
            start=1,
        ):
            print(
                "\n" + "=" * 80
            )

            print(
                f"Question {number}/{len(args.batch)}"
            )

            try:
                run_question(
                    question,
                    df,
                )

            except Exception as exc:
                print(
                    f"\nError: {exc}"
                )

            if (
                number < len(args.batch)
                and args.batch_delay > 0
            ):
                time.sleep(
                    args.batch_delay
                )

        print(
            "\n" + "=" * 80
        )

        print(
            "Batch complete."
        )

        return

    if args.question:
        run_question(
            args.question,
            df,
        )
        return

    while True:
        try:
            question = input(
                "\n> "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt,
        ):
            print()
            break

        if not question:
            continue

        if question.lower() in {
            "exit",
            "quit",
        }:
            break

        try:
            run_question(
                question,
                df,
            )

        except Exception as exc:
            print(
                f"\nError: {exc}"
            )


if __name__ == "__main__":
    main()