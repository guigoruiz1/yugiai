from openai import OpenAI
import argparse
import json
import time

import pandas as pd
import dotenv
import yugiquery as yq

MODEL = "moonshotai/kimi-k3"
# MODEL = "mistralai/mistral-nemotron"
BASE_URL = "https://integrate.api.nvidia.com/v1"

MAX_RETRIES = 4
RETRY_DELAYS = [5, 15, 30, 60]

client = OpenAI(
    base_url=BASE_URL,
    api_key=dotenv.get_key("key.env", "API_KEY"),
)


def load_cards_data():
    df, _ = yq.load_latest("cards")

    if not isinstance(df, pd.DataFrame):
        raise RuntimeError("Failed to load Cards dataset.")

    required = [
        "Name",
        "Card type",
        "Primary type",
        "ATK",
        "DEF",
        "Level/Rank/Link",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    df = df.copy()

    for column in ["ATK", "DEF", "Level/Rank/Link"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in df.columns:
        if df[column].dtype == "object":
            df[column] = df[column].fillna("").astype(str).str.strip()

    if "Attribute" in df.columns:
        df["Attribute"] = df["Attribute"].fillna("").astype(str).str.strip().str.upper()

    return df


QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "query_cards",
        "description": (
            "Query the Yu-Gi-Oh card dataset. "
            "Use filters to restrict cards, rank to find strongest/weakest "
            "cards, aggregation for statistics, and grouping for statistics "
            "by category."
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
                                "description": "Exact dataset column name.",
                            },
                            "operator": {
                                "type": "string",
                                "enum": [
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
                                ],
                            },
                            "value": {
                                "description": (
                                    "Value to compare against. "
                                    "Use a two-element array for between "
                                    "and an array for in/not_in."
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
                            "description": "Exact numerical column name.",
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
                        "Use null when no statistic is requested."
                    ),
                    "properties": {
                        "column": {
                            "type": ["string", "null"],
                            "description": (
                                "Exact numerical column name. " "Use null for count."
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
                                "Columns to group by. Empty for one " "overall value."
                            ),
                            "items": {
                                "type": "string",
                            },
                        },
                    },
                    "required": ["column", "function", "group_by"],
                    "additionalProperties": False,
                },
                "select": {
                    "type": "array",
                    "description": "Columns to return.",
                    "items": {
                        "type": "string",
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


def build_system_prompt(df):
    columns = list(df.columns)

    return f"""
Translate the user's Yu-Gi-Oh question into one query_cards tool call.

Dataset columns:
{columns}

Semantic mappings:
- "monster" means Card type = "Monster Card".
- Dragon, Warrior, Spellcaster, etc. refer to Race.
- DARK, LIGHT, FIRE, WATER, EARTH, WIND, DIVINE refer to Attribute.
- Fusion, Synchro, Xyz, Link, Ritual, Effect, Normal, etc. refer to Primary type.
- Level, Rank and Link rating use Level/Rank/Link.
- ATK and DEF refer to their respective columns.

Rules:
- Understand the meaning of the question rather than matching keywords.
- Use filters for conditions.
- Apply filters before ranking or aggregation.
- "strongest" means highest ATK unless another stat is specified.
- "weakest" means lowest ATK unless another stat is specified.
- Use rank for highest, lowest, strongest, weakest, top N and bottom N.
- Use aggregation for averages, totals, minima, maxima and counts.
- "how many" means aggregation with function count.
- For count queries, use column null and leave select empty.
- Use group_by when the question asks for a statistic for each category.
- Do not use aggregation for a ranking question unless the question also
  explicitly asks for a statistic.
- Set aggregation to null when no aggregation is needed.
- Set rank to null when no ranking is needed.
- Do not invent column names or values.
- Use exact dataset column names.
- For ranked cards, select Name and the ranking column.
- Do not calculate the answer yourself. Express the required operation
  in the tool call.
""".strip()


FILTER_OPERATORS = {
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
}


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

        if operator == "between":
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError("between requires exactly two values.")

        if operator in {"in", "not_in"}:
            if not isinstance(value, list):
                raise ValueError(f"{operator} requires a list.")

    rank = query.get("rank")

    if rank is not None:
        if not isinstance(rank, dict):
            raise ValueError("rank must be an object.")

        if rank.get("column") not in columns:
            raise ValueError(f"Unknown ranking column: {rank.get('column')}")

        if rank.get("direction") not in {"asc", "desc"}:
            raise ValueError("rank direction must be asc or desc.")

        if (
            not isinstance(rank.get("limit"), int)
            or isinstance(rank.get("limit"), bool)
            or rank["limit"] <= 0
        ):
            raise ValueError("rank limit must be a positive integer.")

    aggregation = query.get("aggregation")

    if aggregation is not None:
        if not isinstance(aggregation, dict):
            raise ValueError("aggregation must be an object.")

        function = aggregation.get("function")

        if function not in AGGREGATIONS:
            raise ValueError(f"Unknown aggregation: {function}")

        column = aggregation.get("column")

        if function == "count":
            if column is not None:
                raise ValueError("Count aggregation must use column=null.")
        elif column not in columns:
            raise ValueError(f"Unknown aggregation column: {column}")

        group_by = aggregation.get("group_by")

        if not isinstance(group_by, list):
            raise ValueError("group_by must be a list.")

        for group_column in group_by:
            if group_column not in columns:
                raise ValueError(f"Unknown group_by column: {group_column}")

    select = query.get("select")

    if not isinstance(select, list):
        raise ValueError("select must be a list.")

    for column in select:
        if column not in columns:
            raise ValueError(f"Unknown selected column: {column}")

    limit = query.get("limit")

    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

    return query


def apply_filter(df, item):
    column = item["column"]
    operator = item["operator"]
    value = item["value"]
    series = df[column]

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

    elif operator == "greater_than":
        mask = series > value

    elif operator == "greater_or_equal":
        mask = series >= value

    elif operator == "less_than":
        mask = series < value

    elif operator == "less_or_equal":
        mask = series <= value

    elif operator == "between":
        lower, upper = value
        mask = series.between(lower, upper)

    elif operator == "in":
        mask = series.isin(value)

    elif operator == "not_in":
        mask = ~series.isin(value)

    else:
        raise ValueError(f"Unsupported filter operator: {operator}")

    return df.loc[mask].copy()


def apply_rank(df, rank):
    column = rank["column"]
    direction = rank["direction"]
    limit = rank["limit"]

    ranked = df.dropna(subset=[column]).copy()

    if ranked.empty:
        return ranked

    ascending = direction == "asc"

    ranked = ranked.sort_values(
        by=column,
        ascending=ascending,
        kind="mergesort",
    )

    cutoff = ranked.iloc[min(limit, len(ranked)) - 1][column]

    if ascending:
        ranked = ranked[ranked[column] <= cutoff]
    else:
        ranked = ranked[ranked[column] >= cutoff]

    return ranked.reset_index(drop=True)


def apply_aggregation(df, aggregation):
    function = aggregation["function"]
    column = aggregation.get("column")
    group_by = aggregation["group_by"]

    if group_by:
        if function == "count":
            return df.groupby(group_by, dropna=False).size().reset_index(name="count")

        return df.groupby(group_by, dropna=False)[column].agg(function).reset_index()

    if function == "count":
        return pd.DataFrame({"count": [len(df)]})

    value = getattr(df[column], function)()

    return pd.DataFrame(
        {
            column: [value],
        }
    )


def execute_query(query, df):
    result = df.copy()

    for item in query["filters"]:
        result = apply_filter(result, item)

    if query["rank"] is not None:
        result = apply_rank(result, query["rank"])

    if query["aggregation"] is not None:
        result = apply_aggregation(
            result,
            query["aggregation"],
        )

    if query["select"]:
        missing = [column for column in query["select"] if column not in result.columns]

        if missing:
            raise ValueError(
                "Selected columns are not available after "
                f"query operations: {missing}"
            )

        result = result[query["select"]].copy()

    if query["limit"] is not None:
        result = result.head(query["limit"]).copy()

    return result.reset_index(drop=True)


def generate_query(question, df):
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": build_system_prompt(df),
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
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )

            if response.usage:
                print(
                    "\nUsage: "
                    f"{response.usage.prompt_tokens:,} input, "
                    f"{response.usage.completion_tokens:,} output, "
                    f"{response.usage.total_tokens:,} total"
                )

            message = response.choices[0].message

            if not message.tool_calls:
                raise ValueError("Model did not produce a query.")

            tool_call = message.tool_calls[0]

            if tool_call.function.name != "query_cards":
                raise ValueError(f"Unexpected tool: {tool_call.function.name}")

            try:
                query = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Model returned invalid tool arguments: " f"{exc}"
                ) from exc

            return validate_query(query, df)

        except Exception as exc:
            status_code = getattr(exc, "status_code", None)

            if status_code != 429:
                raise

            if attempt >= MAX_RETRIES:
                raise RuntimeError(
                    "NVIDIA API rate limit persisted after " f"{MAX_RETRIES} retries."
                ) from exc

            delay = RETRY_DELAYS[attempt]

            print(f"\nRate limited by NVIDIA. " f"Retrying in {delay} seconds...")

            time.sleep(delay)

    raise RuntimeError("Unexpected retry state.")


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


def format_answer(question, query, result):
    if result.empty:
        return "No matching cards were found."

    aggregation = query["aggregation"]
    rank = query["rank"]

    if aggregation and aggregation["function"] == "count":
        if aggregation["group_by"]:
            group_columns = aggregation["group_by"]
            value_column = "count"
            parts = []

            for _, row in result.iterrows():
                groups = [str(row[column]) for column in group_columns]

                label = " / ".join(groups)

                parts.append(f"{label}: {int(row[value_column]):,}")

            return "; ".join(parts) + "."

        count = int(result.iloc[0]["count"])

        return f"There are {count:,} matching cards."

    if aggregation and aggregation["group_by"]:
        column = aggregation["column"]
        function = aggregation["function"]

        labels = {
            "mean": "average",
            "median": "median",
            "sum": "total",
            "min": "minimum",
            "max": "maximum",
        }

        label = labels.get(function, function)
        group_columns = aggregation["group_by"]
        parts = []

        for _, row in result.iterrows():
            groups = [str(row[group_column]) for group_column in group_columns]

            group_text = " / ".join(groups)

            parts.append(f"{group_text}: {format_number(row[column])}")

        return (
            f"The {label} {column} by "
            f"{', '.join(group_columns)} is: " + "; ".join(parts) + "."
        )

    if aggregation:
        column = aggregation["column"]
        function = aggregation["function"]

        labels = {
            "mean": "average",
            "median": "median",
            "sum": "total",
            "min": "minimum",
            "max": "maximum",
        }

        label = labels.get(function, function)
        value = result.iloc[0][column]

        return f"The {label} {column} is " f"{format_number(value)}."

    if rank:
        column = rank["column"]
        direction = rank["direction"]

        adjective = "highest" if direction == "desc" else "lowest"

        if "Name" in result.columns:
            names = result["Name"].tolist()
            value = format_number(result.iloc[0][column])

            if len(names) == 1:
                return f"{names[0]} has the {adjective} " f"{column}, at {value}."

            return (
                f"The cards with the {adjective} {column} "
                f"are {format_names(names)}, "
                f"all at {value}."
            )

    if "Name" in result.columns:
        if len(result) == 1:
            row = result.iloc[0]
            details = []

            for column in result.columns:
                if column != "Name":
                    details.append(f"{column}: " f"{format_number(row[column])}")

            if details:
                return f"{row['Name']}: " + ", ".join(details) + "."

            return str(row["Name"])

        return "Matching cards: " + format_names(result["Name"].tolist()) + "."

    return result.to_string(index=False)


def run_question(question, df):
    print(f"\nQuestion: {question}")

    query = generate_query(question, df)

    print("\nQuery:")
    print(json.dumps(query, indent=2))

    result = execute_query(query, df)

    print("\nResult:")

    if result.empty:
        print("(empty)")
    else:
        print(result.to_string(index=False))

    answer = format_answer(
        question,
        query,
        result,
    )

    print("\nAnswer:")
    print(answer)

    return {
        "question": question,
        "query": query,
        "result": result,
        "answer": answer,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Yu-Gi-Oh QA assistant using yugiquery data")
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
        help=("Delay between batch questions " "(default: 3 seconds)"),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("Yu-Gi-Oh QA assistant using yugiquery data")

    df = load_cards_data()

    print(f"Cards data loaded: {len(df):,} cards")

    if args.batch:
        print(f"\nRunning {len(args.batch)} questions...")

        if args.batch_delay > 0:
            print(f"Batch delay: {args.batch_delay:g} seconds")

        for number, question in enumerate(
            args.batch,
            start=1,
        ):
            print("\n" + "=" * 80)
            print(f"Question {number}/{len(args.batch)}")

            try:
                run_question(question, df)

            except Exception as exc:
                print(f"\nError: {exc}")

            if number < len(args.batch) and args.batch_delay > 0:
                time.sleep(args.batch_delay)

        print("\n" + "=" * 80)
        print("Batch complete.")

        return

    if args.question:
        run_question(args.question, df)
        return

    while True:
        try:
            question = input("\n> ").strip()

        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            break

        try:
            run_question(question, df)

        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
