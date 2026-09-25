from __future__ import annotations

import ast
import math
from pathlib import Path

import pandas as pd
import streamlit as st

from AI import execute_query, run_question

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data")

st.set_page_config(
    page_title="YugiQuery Data Explorer",
    layout="wide",
)


# ============================================================
# Constants
# ============================================================

DATE_NAME_HINTS = (
    "date",
    "time",
    "timestamp",
    "created",
    "updated",
    "modified",
    "released",
    "release",
)

FILTER_NONE = "None"

FILTERS_STATE_KEY = "data_explorer_active_filters"
FILTER_COUNTER_KEY = "data_explorer_filter_counter"
FILTER_ROW_PREFIX = "data_explorer_filter"

AI_QUERY_KEY = "ai_query"
AI_QUERY_DATASET_KEY = "ai_query_dataset"
AI_DASHBOARD_QUERY_KEY = "ai_dashboard_query"


# ============================================================
# General data helpers
# ============================================================


def looks_like_date_column(column_name: str) -> bool:
    """Return True when a column name strongly suggests a date/time field."""

    name = column_name.lower().strip()

    return name in DATE_NAME_HINTS or any(
        name.startswith(f"{hint}_")
        or name.endswith(f"_{hint}")
        or f"_{hint}_" in name
        for hint in DATE_NAME_HINTS
    )


def flatten_value(value) -> list:
    """
    Flatten tuple/list/set values into individual values.

    String representations of tuple/list/set values are also parsed.
    """

    if value is None:
        return []

    if isinstance(value, (tuple, list, set)):
        flattened = []
        for item in value:
            flattened.extend(flatten_value(item))
        return flattened

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        if value == "?":
            return ["?"]

        if value.startswith(("(", "[", "{")):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, (tuple, list, set)):
                    return flatten_value(parsed)
            except (ValueError, SyntaxError):
                pass

        return [value]

    return [value]


def flatten_series(series: pd.Series) -> pd.Series:
    """Flatten potentially nested tuple/list/set values in a series."""

    values = []

    for value in series:
        values.extend(flatten_value(value))

    return pd.Series(values, dtype="object")


def numeric_values(series: pd.Series) -> pd.Series:
    """
    Flatten and convert a series to numeric values.

    Invalid values, literal '?' and infinite values are removed.
    """

    values = pd.to_numeric(
        flatten_series(series),
        errors="coerce",
    )

    values = values.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )

    return values.dropna()


def datetime_series(series: pd.Series) -> pd.Series:
    """
    Convert a series to datetime for plotting/filtering.

    The original dataframe is never modified.
    """

    return pd.to_datetime(
        series,
        errors="coerce",
        format="mixed",
    )


def categorical_values(series: pd.Series) -> pd.Series:
    """
    Flatten a series for categorical plotting/filtering.

    Missing values and literal '?' are excluded.
    """

    values = flatten_series(series)

    if values.empty:
        return values

    values = values.astype("string").str.strip()

    return values[
        values.notna()
        & values.ne("")
        & values.ne("?")
        & values.ne("<NA>")
    ]


# ============================================================
# Type inference
# ============================================================


def numeric_conversion_score(series: pd.Series) -> float:
    """Estimate how safely a series can be interpreted as numeric."""

    values = flatten_series(series.dropna())

    if values.empty:
        return 0.0

    converted = pd.to_numeric(
        values,
        errors="coerce",
    )

    return float(converted.notna().mean())


def datetime_conversion_score(series: pd.Series) -> float:
    """Estimate how safely a series can be interpreted as datetime."""

    non_null = series.dropna()

    if non_null.empty:
        return 0.0

    non_unknown = non_null[
        non_null.astype(str).str.strip() != "?"
    ]

    if non_unknown.empty:
        return 0.0

    converted = datetime_series(non_unknown)

    return float(converted.notna().mean())


def infer_column_type(
    series: pd.Series,
    column_name: str,
) -> str:
    """
    Infer a useful display/plotting type.

    Returns one of:
        numeric
        datetime
        categorical
        text
    """

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if series.dropna().empty:
        return "text"

    if (
        looks_like_date_column(column_name)
        and datetime_conversion_score(series) >= 0.70
    ):
        return "datetime"

    if numeric_conversion_score(series) >= 0.95:
        return "numeric"

    if datetime_conversion_score(series) >= 0.98:
        return "datetime"

    unique_count = series.dropna().astype(str).nunique()

    if unique_count < 50:
        return "categorical"

    return "text"


def infer_column_types(df: pd.DataFrame) -> dict[str, str]:
    """Infer types for all visible dataframe columns."""

    return {
        column: infer_column_type(df[column], column)
        for column in df.columns
        if not column.endswith("__unknown")
    }


def is_unique_column(series: pd.Series) -> bool:
    """
    Return True when every non-missing value in the column is unique.

    Literal '?' is treated as a real value.
    """

    non_null = series.dropna()

    if non_null.empty:
        return False

    return non_null.astype(str).nunique() == len(non_null)


def get_column_groups(
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    set[str],
]:
    """
    Build the visible and interactive column groups.

    Unique columns remain visible in the table but are excluded from
    filters, sorting and plotting.
    """

    visible_columns = [
        column
        for column in df.columns
        if not column.endswith("__unknown")
    ]

    unique_columns = {
        column
        for column in visible_columns
        if is_unique_column(df[column])
    }

    groups = {
        "numeric": [],
        "datetime": [],
        "categorical": [],
        "text": [],
    }

    for column in visible_columns:
        if column in unique_columns:
            continue

        column_type = column_types.get(column)

        if column_type in groups:
            groups[column_type].append(column)

    for columns in groups.values():
        columns.sort(key=str.lower)

    return (
        visible_columns,
        groups["numeric"],
        groups["datetime"],
        groups["categorical"],
        groups["text"],
        unique_columns,
    )


# ============================================================
# Histogram helpers
# ============================================================


def is_integer_like(values: pd.Series) -> bool:
    """Return True when all valid values are integer-valued."""

    if values.empty:
        return False

    return bool((values % 1 == 0).all())


def nice_bin_widths(
    value_range: float,
    target_bins: int = 10,
) -> list[int]:
    """
    Generate sensible integer bin widths using a 1/2/5 × 10^n progression.
    """

    if value_range <= 0:
        return [1]

    raw_width = value_range / target_bins
    exponent = math.floor(math.log10(raw_width))

    widths = set()

    for current_exponent in range(exponent - 2, exponent + 4):
        scale = 10**current_exponent

        for multiplier in (1, 2, 5):
            width = multiplier * scale

            if width >= 1:
                widths.add(int(width))

    return sorted(widths)


def choose_integer_bin_width(
    minimum: int,
    maximum: int,
) -> int:
    """Choose a sensible integer bin width based on the value range."""

    value_range = maximum - minimum

    if value_range <= 13:
        return 1

    widths = nice_bin_widths(value_range)

    suitable = [
        width
        for width in widths
        if 5 <= value_range / width <= 20
    ]

    if suitable:
        return suitable[0]

    return min(
        widths,
        key=lambda width: abs(value_range / width - 10),
    )


def make_numeric_histogram(
    values: pd.Series,
    bin_width: float,
) -> pd.Series:
    """
    Create a histogram using a fixed bin width.

    Integer-valued histograms are aligned to integer multiples of the
    bin width. Non-integer histograms use pandas interval binning.
    """

    if values.empty or bin_width <= 0:
        return pd.Series(dtype="int64")

    minimum = float(values.min())
    maximum = float(values.max())

    first_edge = math.floor(minimum / bin_width) * bin_width
    last_edge = (math.floor(maximum / bin_width) + 1) * bin_width

    if last_edge <= first_edge:
        last_edge = first_edge + bin_width

    number_of_bins = max(
        1,
        math.ceil(
            (last_edge - first_edge) / bin_width
        ),
    )

    edges = [
        first_edge + index * bin_width
        for index in range(number_of_bins + 1)
    ]

    categories = pd.cut(
        values,
        bins=edges,
        include_lowest=True,
        right=False,
    )

    counts = categories.value_counts().sort_index()

    lower_bounds = [
        interval.left
        for interval in counts.index
    ]

    if (
        is_integer_like(values)
        and float(bin_width).is_integer()
    ):
        index = [int(value) for value in lower_bounds]
    else:
        index = lower_bounds

    histogram = pd.Series(
        counts.to_numpy(),
        index=index,
        dtype="int64",
    )

    histogram.index.name = "Value"

    return histogram


# ============================================================
# Datetime plotting helpers
# ============================================================


def make_datetime_frequency(
    values: pd.Series,
) -> tuple[pd.Series, str]:
    """Choose a sensible time resolution automatically."""

    minimum = values.min()
    maximum = values.max()
    span = maximum - minimum

    if span.days >= 365 * 3:
        frequency = values.dt.to_period("Y").astype(str)
        label = "Year"
    elif span.days >= 90:
        frequency = values.dt.to_period("M").astype(str)
        label = "Month"
    elif span.days >= 2:
        frequency = values.dt.floor("D")
        label = "Day"
    else:
        frequency = values.dt.floor("h")
        label = "Hour"

    counts = frequency.value_counts().sort_index()
    counts.index.name = label

    return counts, label


# ============================================================
# Filter helpers
# ============================================================


def filter_categorical_rows(
    series: pd.Series,
    selected_values: list[str],
    include_unknown: bool,
) -> pd.Series:
    """
    Return a row mask for a categorical filter.

    A row matches when at least one flattened value is selected.
    """

    selected = {
        str(value).strip()
        for value in selected_values
    }

    if include_unknown:
        selected.add("?")

    if not selected:
        return pd.Series(
            False,
            index=series.index,
            dtype=bool,
        )

    def matches(value) -> bool:
        values = {
            str(item).strip()
            for item in flatten_value(value)
            if str(item).strip() not in {"", "<NA>"}
        }

        return bool(values & selected)

    return series.map(matches)


def filter_numeric_rows(
    series: pd.Series,
    minimum: float,
    maximum: float,
) -> pd.Series:
    """Return rows containing at least one numeric value in the range."""

    def matches(value) -> bool:
        values = flatten_value(value)

        if not values:
            return False

        for item in values:
            try:
                numeric_value = float(item)
            except (TypeError, ValueError):
                continue

            if not math.isfinite(numeric_value):
                continue

            if minimum <= numeric_value <= maximum:
                return True

        return False

    return series.map(matches)


def filter_datetime_rows(
    series: pd.Series,
    minimum: pd.Timestamp,
    maximum: pd.Timestamp,
) -> pd.Series:
    """Return a row mask for a date/time range filter."""

    converted = datetime_series(series)

    return converted.ge(minimum) & converted.le(maximum)


# ============================================================
# Data loading
# ============================================================


@st.cache_data(show_spinner="Loading dataset...")
def load_data(
    path: str,
    modified_time: float,
    file_size: int,
) -> pd.DataFrame:
    """
    Load a CSV or compressed CSV.

    Literal '?' values are preserved in the original dataframe.
    """

    del modified_time, file_size

    df = pd.read_csv(
        path,
        compression="infer",
        low_memory=False,
        keep_default_na=True,
        na_values=[
            "",
            "nan",
            "NaN",
            "None",
            "null",
            "NULL",
        ],
    )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    unknown_columns: dict[str, str] = {}

    for column in df.columns:
        if not (
            pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
        ):
            continue

        series = (
            df[column]
            .astype("string")
            .str.strip()
        )

        unknown_mask = series.eq("?")

        if unknown_mask.any():
            unknown_column = f"{column}__unknown"

            df[unknown_column] = (
                unknown_mask.fillna(False)
            )

            unknown_columns[column] = unknown_column

        df[column] = series

    df.attrs["column_types"] = infer_column_types(df)
    df.attrs["unknown_columns"] = unknown_columns

    return df


# ============================================================
# Filter state
# ============================================================


def filter_key(
    filter_id: int,
    suffix: str,
) -> str:
    """Build a unique Streamlit key for a filter control."""

    return f"{FILTER_ROW_PREFIX}_{filter_id}_{suffix}"


def create_filter(
    filter_type_columns: dict[str, list[str]],
) -> None:
    """Add a new filter row with sensible defaults."""

    available_types = [
        filter_type
        for filter_type, columns in filter_type_columns.items()
        if columns
    ]

    if not available_types:
        return

    filter_id = (
        st.session_state.get(FILTER_COUNTER_KEY, 0) + 1
    )

    st.session_state[FILTER_COUNTER_KEY] = filter_id

    active_ids = list(
        st.session_state.get(
            FILTERS_STATE_KEY,
            [],
        )
    )

    active_ids.append(filter_id)
    st.session_state[FILTERS_STATE_KEY] = active_ids

    default_type = available_types[0]
    default_column = filter_type_columns[default_type][0]

    st.session_state[filter_key(filter_id, "type")] = default_type
    st.session_state[filter_key(filter_id, "column")] = default_column


def remove_filter(filter_id: int) -> None:
    """Remove one filter row."""

    st.session_state[FILTERS_STATE_KEY] = [
        current_id
        for current_id in st.session_state.get(
            FILTERS_STATE_KEY,
            [],
        )
        if current_id != filter_id
    ]


def reset_filters() -> None:
    """Remove all active filters."""

    st.session_state[FILTERS_STATE_KEY] = []


def initialise_filter_state() -> None:
    """Initialise filter state if it does not yet exist."""

    st.session_state.setdefault(FILTERS_STATE_KEY, [])
    st.session_state.setdefault(FILTER_COUNTER_KEY, 0)


# ============================================================
# AI → sidebar filter state
# ============================================================


def clear_filter_control_state() -> None:
    """Remove widget state associated with existing filter rows."""

    active_ids = st.session_state.get(
        FILTERS_STATE_KEY,
        [],
    )

    prefixes = {
        f"{FILTER_ROW_PREFIX}_{filter_id}_"
        for filter_id in active_ids
    }

    for key in list(st.session_state.keys()):
        if any(key.startswith(prefix) for prefix in prefixes):
            del st.session_state[key]


def add_ai_filter(
    filter_type_columns: dict[str, list[str]],
    column: str,
    filter_type: str,
    **values,
) -> None:
    """Create one sidebar filter row from an AI query condition."""

    if column not in filter_type_columns.get(filter_type, []):
        return

    filter_id = (
        st.session_state.get(FILTER_COUNTER_KEY, 0) + 1
    )

    st.session_state[FILTER_COUNTER_KEY] = filter_id

    active_ids = list(
        st.session_state.get(
            FILTERS_STATE_KEY,
            [],
        )
    )
    active_ids.append(filter_id)
    st.session_state[FILTERS_STATE_KEY] = active_ids

    st.session_state[filter_key(filter_id, "type")] = filter_type
    st.session_state[filter_key(filter_id, "column")] = column

    if filter_type == "Categorical":
        st.session_state[
            filter_key(
                filter_id,
                f"values_{column}",
            )
        ] = list(values.get("selected_values", []))

        st.session_state[
            filter_key(
                filter_id,
                f"unknown_{column}",
            )
        ] = bool(values.get("include_unknown", False))

    elif filter_type == "Numeric":
        minimum = values.get("minimum")
        maximum = values.get("maximum")

        if minimum is None or maximum is None:
            return

        st.session_state[
            filter_key(
                filter_id,
                f"range_{column}",
            )
        ] = (minimum, maximum)

    elif filter_type == "Date / time":
        minimum = values.get("minimum")
        maximum = values.get("maximum")

        if minimum is None or maximum is None:
            return

        st.session_state[
            filter_key(
                filter_id,
                f"dates_{column}",
            )
        ] = (
            pd.Timestamp(minimum).date(),
            pd.Timestamp(maximum).date(),
        )


def apply_ai_filters_to_sidebar(
    query: dict,
    df: pd.DataFrame,
    filter_type_columns: dict[str, list[str]],
) -> None:
    """
    Replace the current sidebar filters with filters represented
    by an AI-generated dashboard query.

    Unsupported query conditions are left to the dashboard query
    rather than silently changing their meaning.
    """

    initialise_filter_state()
    clear_filter_control_state()
    st.session_state[FILTERS_STATE_KEY] = []

    for item in query.get("filters", []):
        column = item.get("column")
        operator = item.get("operator")
        value = item.get("value")

        if column not in df.columns:
            continue

        column_type = infer_column_type(
            df[column],
            column,
        )

        if column_type == "categorical":
            options = categorical_values(df[column]).unique().tolist()

            if operator == "equals":
                add_ai_filter(
                    filter_type_columns,
                    column,
                    "Categorical",
                    selected_values=[str(value)],
                )

            elif operator == "in" and isinstance(value, list):
                add_ai_filter(
                    filter_type_columns,
                    column,
                    "Categorical",
                    selected_values=[
                        str(item_value)
                        for item_value in value
                    ],
                )

            elif operator == "not_equals":
                selected = [
                    option
                    for option in options
                    if str(option) != str(value)
                ]

                add_ai_filter(
                    filter_type_columns,
                    column,
                    "Categorical",
                    selected_values=selected,
                )

            elif operator == "not_in" and isinstance(value, list):
                excluded = {
                    str(item_value)
                    for item_value in value
                }

                selected = [
                    option
                    for option in options
                    if str(option) not in excluded
                ]

                add_ai_filter(
                    filter_type_columns,
                    column,
                    "Categorical",
                    selected_values=selected,
                )

            continue

        if column_type == "numeric":
            numeric = numeric_values(df[column])

            if numeric.empty:
                continue

            data_minimum = float(numeric.min())
            data_maximum = float(numeric.max())

            if operator == "equals":
                minimum = maximum = float(value)

            elif operator == "greater_than":
                minimum = float(value) + 1
                maximum = data_maximum

            elif operator == "greater_or_equal":
                minimum = float(value)
                maximum = data_maximum

            elif operator == "less_than":
                minimum = data_minimum
                maximum = float(value) - 1

            elif operator == "less_or_equal":
                minimum = data_minimum
                maximum = float(value)

            elif operator == "between":
                if not isinstance(value, list) or len(value) != 2:
                    continue

                minimum = float(value[0])
                maximum = float(value[1])

            else:
                continue

            minimum = max(data_minimum, minimum)
            maximum = min(data_maximum, maximum)

            if minimum > maximum:
                continue

            add_ai_filter(
                filter_type_columns,
                column,
                "Numeric",
                minimum=math.floor(minimum),
                maximum=math.ceil(maximum),
            )

            continue

        if column_type == "datetime":
            dates = datetime_series(df[column]).dropna()

            if dates.empty:
                continue

            data_minimum = dates.min()
            data_maximum = dates.max()

            if operator == "equals":
                minimum = maximum = pd.Timestamp(value)

            elif operator == "greater_than":
                minimum = (
                    pd.Timestamp(value)
                    + pd.Timedelta(nanoseconds=1)
                )
                maximum = data_maximum

            elif operator == "greater_or_equal":
                minimum = pd.Timestamp(value)
                maximum = data_maximum

            elif operator == "less_than":
                minimum = data_minimum
                maximum = (
                    pd.Timestamp(value)
                    - pd.Timedelta(nanoseconds=1)
                )

            elif operator == "less_or_equal":
                minimum = data_minimum
                maximum = pd.Timestamp(value)

            elif operator == "between":
                if not isinstance(value, list) or len(value) != 2:
                    continue

                minimum = pd.Timestamp(value[0])
                maximum = pd.Timestamp(value[1])

            else:
                continue

            minimum = max(data_minimum, minimum)
            maximum = min(data_maximum, maximum)

            if minimum > maximum:
                continue

            add_ai_filter(
                filter_type_columns,
                column,
                "Date / time",
                minimum=minimum,
                maximum=maximum,
            )


# ============================================================
# Sidebar filter UI
# ============================================================


def render_filter_controls(
    df: pd.DataFrame,
    filter_type_columns: dict[str, list[str]],
) -> None:
    """Render the complete sidebar filter interface."""

    initialise_filter_state()

    with st.sidebar:
        st.header("Filters")

        add_col, reset_col = st.columns(2)

        with add_col:
            if st.button(
                "Add Filter",
                use_container_width=True,
            ):
                create_filter(filter_type_columns)
                st.rerun()

        with reset_col:
            if st.button(
                "Reset",
                use_container_width=True,
            ):
                reset_filters()
                st.rerun()

        available_filter_types = [
            filter_type
            for filter_type, columns in filter_type_columns.items()
            if columns
        ]

        for filter_id in st.session_state.get(
            FILTERS_STATE_KEY,
            [],
        ):
            render_filter_row(
                df,
                filter_id,
                available_filter_types,
                filter_type_columns,
            )


def render_filter_row(
    df: pd.DataFrame,
    filter_id: int,
    available_filter_types: list[str],
    filter_type_columns: dict[str, list[str]],
) -> None:
    """Render one filter row."""

    st.markdown("---")

    row_col, remove_col = st.columns([5, 1])

    type_key = filter_key(filter_id, "type")
    column_key = filter_key(filter_id, "column")

    current_type = st.session_state.get(
        type_key,
        available_filter_types[0]
        if available_filter_types
        else FILTER_NONE,
    )

    if current_type not in available_filter_types:
        current_type = available_filter_types[0]

    st.session_state[type_key] = current_type

    available_columns = filter_type_columns.get(
        current_type,
        [],
    )

    current_column = st.session_state.get(
        column_key,
        available_columns[0]
        if available_columns
        else FILTER_NONE,
    )

    if current_column not in available_columns:
        current_column = (
            available_columns[0]
            if available_columns
            else FILTER_NONE
        )

    st.session_state[column_key] = current_column

    with row_col:
        selected_type = st.selectbox(
            "Type",
            options=available_filter_types,
            key=type_key,
        )

        type_columns = filter_type_columns[selected_type]

        if st.session_state.get(column_key) not in type_columns:
            st.session_state[column_key] = type_columns[0]

        selected_column = st.selectbox(
            "Column",
            options=type_columns,
            key=column_key,
        )

    with remove_col:
        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "✕",
            key=filter_key(filter_id, "remove"),
            help="Remove this filter",
            use_container_width=True,
        ):
            remove_filter(filter_id)
            st.rerun()

    if selected_type == "Categorical":
        render_categorical_filter(
            df,
            filter_id,
            selected_column,
        )

    elif selected_type == "Numeric":
        render_numeric_filter(
            df,
            filter_id,
            selected_column,
        )

    elif selected_type == "Date / time":
        render_datetime_filter(
            df,
            filter_id,
            selected_column,
        )


def render_categorical_filter(
    df: pd.DataFrame,
    filter_id: int,
    column: str,
) -> None:
    """Render a categorical filter control."""

    options = sorted(
        categorical_values(df[column]).unique().tolist(),
        key=str.lower,
    )

    values_key = filter_key(
        filter_id,
        f"values_{column}",
    )

    unknown_key = filter_key(
        filter_id,
        f"unknown_{column}",
    )

    existing_values = st.session_state.get(
        values_key,
        [],
    )

    if not isinstance(existing_values, list):
        existing_values = []

    valid_values = [
        value
        for value in existing_values
        if value in options
    ]

    if valid_values != existing_values:
        st.session_state[values_key] = valid_values

    st.multiselect(
        "Values",
        options=options,
        key=values_key,
    )

    has_unknown_values = bool(
        df[column]
        .astype("string")
        .eq("?")
        .any()
    )

    if has_unknown_values:
        st.session_state.setdefault(
            unknown_key,
            False,
        )

        st.checkbox(
            "Include unknown (?)",
            key=unknown_key,
        )


def render_numeric_filter(
    df: pd.DataFrame,
    filter_id: int,
    column: str,
) -> None:
    """Render a numeric filter control."""

    values = numeric_values(df[column])

    if values.empty:
        st.info("No valid numeric values available.")
        return

    minimum = math.floor(float(values.min()))
    maximum = math.ceil(float(values.max()))

    range_key = filter_key(
        filter_id,
        f"range_{column}",
    )

    if minimum == maximum:
        value_key = filter_key(
            filter_id,
            f"value_{column}",
        )

        st.session_state.pop(range_key, None)
        st.session_state.setdefault(
            value_key,
            minimum,
        )

        st.number_input(
            "Value",
            min_value=minimum,
            max_value=maximum,
            step=1,
            disabled=True,
            key=value_key,
        )

        return

    value_key = filter_key(
        filter_id,
        f"value_{column}",
    )
    st.session_state.pop(value_key, None)

    existing_range = st.session_state.get(range_key)

    valid_existing_range = (
        isinstance(existing_range, (tuple, list))
        and len(existing_range) == 2
        and minimum <= existing_range[0] <= maximum
        and minimum <= existing_range[1] <= maximum
        and existing_range[0] <= existing_range[1]
    )

    if not valid_existing_range:
        st.session_state[range_key] = (
            minimum,
            maximum,
        )

    st.slider(
        "Range",
        min_value=minimum,
        max_value=maximum,
        step=1,
        key=range_key,
    )


def render_datetime_filter(
    df: pd.DataFrame,
    filter_id: int,
    column: str,
) -> None:
    """Render a date/time filter control."""

    values = datetime_series(df[column]).dropna()

    if values.empty:
        st.info("No valid date/time values available.")
        return

    minimum = values.min().date()
    maximum = values.max().date()

    dates_key = filter_key(
        filter_id,
        f"dates_{column}",
    )

    existing_dates = st.session_state.get(dates_key)

    valid_existing_dates = (
        isinstance(existing_dates, (tuple, list))
        and len(existing_dates) == 2
        and minimum <= existing_dates[0] <= maximum
        and minimum <= existing_dates[1] <= maximum
        and existing_dates[0] <= existing_dates[1]
    )

    if not valid_existing_dates:
        st.session_state[dates_key] = (
            minimum,
            maximum,
        )

    st.date_input(
        "Range",
        min_value=minimum,
        max_value=maximum,
        key=dates_key,
    )


# ============================================================
# Apply sidebar filters
# ============================================================


def apply_sidebar_filters(
    df: pd.DataFrame,
    filter_type_columns: dict[str, list[str]],
) -> pd.DataFrame:
    """Apply all active sidebar filters to the dataframe."""

    mask = pd.Series(
        True,
        index=df.index,
        dtype=bool,
    )

    for filter_id in st.session_state.get(
        FILTERS_STATE_KEY,
        [],
    ):
        filter_type = st.session_state.get(
            filter_key(filter_id, "type")
        )

        filter_column = st.session_state.get(
            filter_key(filter_id, "column")
        )

        if (
            filter_type not in filter_type_columns
            or filter_column
            not in filter_type_columns[filter_type]
            or filter_column not in df.columns
        ):
            continue

        if filter_type == "Categorical":
            mask = apply_categorical_filter(
                df,
                mask,
                filter_id,
                filter_column,
            )

        elif filter_type == "Numeric":
            mask = apply_numeric_filter(
                df,
                mask,
                filter_id,
                filter_column,
            )

        elif filter_type == "Date / time":
            mask = apply_datetime_filter(
                df,
                mask,
                filter_id,
                filter_column,
            )

    return df.loc[mask].copy()


def apply_categorical_filter(
    df: pd.DataFrame,
    mask: pd.Series,
    filter_id: int,
    column: str,
) -> pd.Series:
    """Apply one categorical filter to an existing mask."""

    values_key = filter_key(
        filter_id,
        f"values_{column}",
    )

    unknown_key = filter_key(
        filter_id,
        f"unknown_{column}",
    )

    selected_values = st.session_state.get(
        values_key,
        [],
    )

    include_unknown = st.session_state.get(
        unknown_key,
        False,
    )

    if selected_values or include_unknown:
        mask &= filter_categorical_rows(
            df[column],
            selected_values,
            include_unknown,
        )

    return mask


def apply_numeric_filter(
    df: pd.DataFrame,
    mask: pd.Series,
    filter_id: int,
    column: str,
) -> pd.Series:
    """Apply one numeric filter to an existing mask."""

    range_key = filter_key(
        filter_id,
        f"range_{column}",
    )

    value_key = filter_key(
        filter_id,
        f"value_{column}",
    )

    selected_range = st.session_state.get(range_key)

    if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
        minimum, maximum = selected_range

        mask &= filter_numeric_rows(
            df[column],
            float(minimum),
            float(maximum),
        )

    elif value_key in st.session_state:
        value = st.session_state[value_key]

        mask &= filter_numeric_rows(
            df[column],
            float(value),
            float(value),
        )

    return mask


def apply_datetime_filter(
    df: pd.DataFrame,
    mask: pd.Series,
    filter_id: int,
    column: str,
) -> pd.Series:
    """Apply one date/time filter to an existing mask."""

    dates_key = filter_key(
        filter_id,
        f"dates_{column}",
    )

    selected_range = st.session_state.get(dates_key)

    if isinstance(selected_range, (tuple, list)):
        if len(selected_range) == 2:
            minimum, maximum = selected_range
        elif len(selected_range) == 1:
            minimum = maximum = selected_range[0]
        else:
            return mask

    elif selected_range is not None:
        minimum = maximum = selected_range

    else:
        return mask

    minimum_timestamp = pd.Timestamp(minimum)
    maximum_timestamp = (
        pd.Timestamp(maximum)
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1)
    )

    mask &= filter_datetime_rows(
        df[column],
        minimum_timestamp,
        maximum_timestamp,
    )

    return mask


# ============================================================
# Apply AI dashboard query
# ============================================================


def apply_dashboard_query(
    df: pd.DataFrame,
    query: dict | None,
) -> pd.DataFrame:
    """
    Apply the row-selection portion of an AI query.

    Unlike execute_query(), this intentionally does not perform
    aggregations. The dashboard shows the underlying records
    relevant to the question.
    """

    if query is None:
        return df.copy()

    dashboard_query = {
        "filters": query.get("filters", []),
        "rank": query.get("rank"),
        "aggregation": None,
        "select": [],
        "limit": query.get("limit"),
    }

    return execute_query(
        dashboard_query,
        df,
    )

# ============================================================
# Plot helpers
# ============================================================


def render_numeric_histogram(
    series: pd.Series,
    column: str,
) -> None:
    """Render a numeric histogram."""

    values = numeric_values(series)

    if values.empty:
        st.info(
            "There are no valid numeric values available to plot."
        )
        return

    minimum = values.min()
    maximum = values.max()

    integer_values = is_integer_like(values)
    value_range = maximum - minimum

    if (
        integer_values
        and value_range <= 13
    ):
        histogram = (
            values
            .round()
            .astype("int64")
            .value_counts()
            .sort_index()
        )

        histogram.index.name = column

        st.bar_chart(histogram)

        st.caption(
            f"Histogram: one bar per integer value "
            f"from {int(minimum)} to {int(maximum)}."
        )
        return

    default_width = choose_integer_bin_width(
        int(minimum),
        int(maximum),
    )

    if integer_values:
        options = nice_bin_widths(
            value_range
        )

        if default_width not in options:
            options.append(default_width)

        options = sorted(set(options))

        bin_width = st.select_slider(
            "Bin width",
            options=options,
            value=default_width,
            key=f"plot_bin_width_{column}",
        )

    else:
        default_width = max(
            (maximum - minimum) / 10,
            0.000001,
        )

        bin_width = st.number_input(
            "Bin width",
            min_value=0.000001,
            value=float(default_width),
            step=float(
                max(default_width, 1.0)
            ),
            key=f"plot_bin_width_{column}",
        )

    histogram = make_numeric_histogram(
        values,
        float(bin_width),
    )

    st.bar_chart(histogram)

    st.caption(
        f"Histogram with a bin width of "
        f"{bin_width:g}."
    )


def render_datetime_frequency(
    series: pd.Series,
) -> None:
    """Render a datetime frequency plot."""

    values = datetime_series(series).dropna()

    if values.empty:
        st.info(
            "There are no valid date/time values available to plot."
        )
        return

    counts, frequency_label = (
        make_datetime_frequency(values)
    )

    st.bar_chart(counts)

    st.caption(
        f"Frequency by {frequency_label.lower()}."
    )


def render_categorical_frequency(
    series: pd.Series,
) -> None:
    """Render a categorical/text frequency plot."""

    values = categorical_values(series)
    counts = values.value_counts().head(50)

    if counts.empty:
        st.info(
            "There are no values available to plot."
        )
        return

    st.bar_chart(counts)

    st.caption("Frequency of values.")


def render_histogram_or_frequency(
    df: pd.DataFrame,
    column: str,
    column_type: str,
) -> None:
    """Render the appropriate single-variable frequency plot."""

    series = df[column]

    if column_type == "numeric":
        render_numeric_histogram(
            series,
            column,
        )

    elif column_type == "datetime":
        render_datetime_frequency(series)

    else:
        render_categorical_frequency(series)


def render_xy_plot(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    column_types: dict[str, str],
) -> None:
    """Render an X-vs-Y plot."""

    x_type = column_types.get(
        x_column,
        "text",
    )

    y_type = column_types.get(
        y_column,
        "text",
    )

    if y_type != "numeric":
        st.info(
            "The Y axis must be a numeric column."
        )
        return

    chart_data = df[
        [x_column, y_column]
    ].copy()

    if x_type == "numeric":
        chart_data[x_column] = numeric_series(
            chart_data[x_column]
        )

    elif x_type == "datetime":
        chart_data[x_column] = datetime_series(
            chart_data[x_column]
        )

    chart_data[y_column] = numeric_series(
        chart_data[y_column]
    )

    chart_data = chart_data.dropna(
        subset=[
            x_column,
            y_column,
        ]
    )

    if chart_data.empty:
        st.info(
            "There are no valid values to plot "
            "for this combination."
        )
        return

    if x_type == "numeric":
        st.scatter_chart(
            chart_data,
            x=x_column,
            y=y_column,
        )

        st.caption(
            f"2D scatter plot: "
            f"{len(chart_data):,} "
            "valid X/Y pairs."
        )

    elif x_type == "datetime":
        chart_data = chart_data.sort_values(
            by=x_column
        )

        st.line_chart(
            chart_data,
            x=x_column,
            y=y_column,
        )

        st.caption(
            f"Time-series plot: "
            f"{len(chart_data):,} "
            "valid X/Y pairs."
        )

    else:
        grouped = (
            chart_data
            .groupby(
                x_column,
                observed=True,
            )[y_column]
            .mean()
            .sort_values(
                ascending=False
            )
            .head(50)
        )

        if grouped.empty:
            st.info(
                "There are no numeric values "
                "available for this plot."
            )
            return

        st.bar_chart(grouped)

        st.caption(
            f"Mean {y_column} by {x_column}, "
            "showing the 50 highest categories."
        )


def render_plots(
    df: pd.DataFrame,
    column_types: dict[str, str],
    ordered_columns: list[str],
) -> None:
    """Render the complete plotting section."""

    st.subheader("Plots")

    if not ordered_columns:
        st.info(
            "No suitable columns are available for plotting."
        )
        return

    plot_col1, plot_col2 = st.columns(2)

    with plot_col1:
        plot_x = st.selectbox(
            "X axis",
            options=ordered_columns,
            key="plot_x",
        )

    with plot_col2:
        numeric_columns = [
            column
            for column in ordered_columns
            if column_types.get(column)
            == "numeric"
        ]

        plot_y_options = [
            "None → Histogram",
            *numeric_columns,
        ]

        plot_y = st.selectbox(
            "Y axis",
            options=plot_y_options,
            key="plot_y",
        )

    if plot_x not in df.columns:
        st.info(
            "The selected X-axis column is not present "
            "in the current result."
        )
        return

    try:
        if plot_y == "None → Histogram":
            render_histogram_or_frequency(
                df,
                plot_x,
                column_types.get(
                    plot_x,
                    "text",
                ),
            )
        elif plot_y in df.columns:
            render_xy_plot(
                df,
                plot_x,
                plot_y,
                column_types,
            )
        else:
            st.info(
                "The selected Y-axis column is not present "
                "in the current result."
            )

    except Exception as exc:
        st.warning(
            f"Could not create plot: {exc}"
        )


# ============================================================
# Dataset information
# ============================================================


def render_dataset_information(
    df: pd.DataFrame,
    visible_columns: list[str],
    column_types: dict[str, str],
    numeric_columns: list[str],
    datetime_columns: list[str],
) -> None:
    """Render dataset metadata."""

    with st.expander("Dataset information"):
        info_col1, info_col2, info_col3, info_col4 = (
            st.columns(4)
        )

        with info_col1:
            st.metric(
                "Rows",
                f"{len(df):,}",
            )

        with info_col2:
            st.metric(
                "Columns",
                f"{len(visible_columns):,}",
            )

        with info_col3:
            st.metric(
                "Numeric",
                f"{len(numeric_columns):,}",
            )

        with info_col4:
            st.metric(
                "Date / time",
                f"{len(datetime_columns):,}",
            )

        information = pd.DataFrame(
            {
                "Column": visible_columns,
                "Type": [
                    column_types.get(
                        column,
                        "unknown",
                    )
                    for column in visible_columns
                ],
                "Missing": [
                    int(
                        df[column]
                        .isna()
                        .sum()
                    )
                    for column in visible_columns
                ],
                "?": [
                    int(
                        df[column]
                        .astype("string")
                        .eq("?")
                        .sum()
                    )
                    for column in visible_columns
                ],
                "Unique": [
                    int(
                        df[column].nunique(
                            dropna=True
                        )
                    )
                    for column in visible_columns
                ],
            }
        )

        st.dataframe(
            information,
            width="stretch",
            hide_index=True,
        )


# ============================================================
# Dataset discovery
# ============================================================


if not DATA_DIR.exists():
    st.error(
        f"Data directory not found: `{DATA_DIR}`"
    )
    st.stop()


data_files = sorted(
    [
        path
        for path in DATA_DIR.iterdir()
        if path.is_file()
        and (
            path.suffix.lower()
            in {
                ".csv",
                ".bz2",
                ".gz",
                ".zip",
            }
            or path.name.lower().endswith(
                ".csv.bz2"
            )
            or path.name.lower().endswith(
                ".csv.gz"
            )
        )
    ]
)


if not data_files:
    st.error(
        f"No CSV datasets found in `{DATA_DIR}`."
    )
    st.stop()


# ============================================================
# Dataset selection
# ============================================================


st.title("YugiQuery Data Explorer")


selected_file = st.selectbox(
    "Dataset",
    data_files,
    format_func=lambda path: path.name,
)


modified_time = selected_file.stat().st_mtime
file_size = selected_file.stat().st_size

df = load_data(
    str(selected_file),
    modified_time,
    file_size,
)


# ============================================================
# Reset AI query when dataset changes
# ============================================================


current_dataset_key = str(selected_file)

if (
    st.session_state.get(AI_QUERY_DATASET_KEY)
    != current_dataset_key
):
    st.session_state[
        AI_QUERY_DATASET_KEY
    ] = current_dataset_key

    st.session_state[AI_QUERY_KEY] = None
    st.session_state[AI_DASHBOARD_QUERY_KEY] = None


# ============================================================
# Source dataframe metadata
# ============================================================


source_column_types = df.attrs.get(
    "column_types",
    {},
)

unknown_columns = df.attrs.get(
    "unknown_columns",
    {},
)

(
    source_visible_columns,
    source_numeric_columns,
    source_datetime_columns,
    source_categorical_columns,
    source_text_columns,
    source_unique_columns,
) = get_column_groups(
    df,
    source_column_types,
)

source_ordered_columns = [
    *source_numeric_columns,
    *source_datetime_columns,
    *source_categorical_columns,
    *source_text_columns,
]

filter_type_columns = {
    "Categorical": source_categorical_columns,
    "Numeric": source_numeric_columns,
    "Date / time": source_datetime_columns,
}


# ============================================================
# Apply AI-generated sidebar filters
# ============================================================


ai_dashboard_query = st.session_state.get(
    AI_DASHBOARD_QUERY_KEY
)

if ai_dashboard_query is not None:
    ai_dashboard_dataset = st.session_state.get(
        AI_QUERY_DATASET_KEY
    )

    if ai_dashboard_dataset == current_dataset_key:
        stored_filter_signature = st.session_state.get(
            "ai_dashboard_filter_signature"
        )

        current_filter_signature = repr(
            ai_dashboard_query.get(
                "filters",
                [],
            )
        )

        if (
            stored_filter_signature
            != current_filter_signature
        ):
            apply_ai_filters_to_sidebar(
                ai_dashboard_query,
                df,
                filter_type_columns,
            )

            st.session_state[
                "ai_dashboard_filter_signature"
            ] = current_filter_signature


# ============================================================
# Dataset information
# ============================================================


render_dataset_information(
    df,
    source_visible_columns,
    source_column_types,
    source_numeric_columns,
    source_datetime_columns,
)


# ============================================================
# Sidebar filters
# ============================================================


render_filter_controls(
    df,
    filter_type_columns,
)


# ============================================================
# Apply sidebar filters
# ============================================================


df_filtered = apply_sidebar_filters(
    df,
    filter_type_columns,
)


# ============================================================
# Apply AI dashboard row selection
# ============================================================


if ai_dashboard_query is not None:
    try:
        dashboard_query = dict(
            ai_dashboard_query
        )

        # The AI-generated filters are already represented by the
        # sidebar state. Do not apply them a second time here.
        dashboard_query["filters"] = []

        # Aggregation is an answer operation, not a dashboard
        # row-selection operation.
        dashboard_query["aggregation"] = None

        # The dashboard should show complete rows.
        dashboard_query["select"] = []

        df_filtered = apply_dashboard_query(
            df_filtered,
            dashboard_query,
        )

    except Exception as exc:
        st.warning(
            f"Could not apply the AI query to the dashboard: {exc}"
        )


# ============================================================
# Current result metadata
# ============================================================


result_column_types = infer_column_types(
    df_filtered
)

(
    result_visible_columns,
    result_numeric_columns,
    result_datetime_columns,
    result_categorical_columns,
    result_text_columns,
    result_unique_columns,
) = get_column_groups(
    df_filtered,
    result_column_types,
)

result_ordered_columns = [
    *result_numeric_columns,
    *result_datetime_columns,
    *result_categorical_columns,
    *result_text_columns,
]


# ============================================================
# Results
# ============================================================


st.subheader("Results")


displayed_rows = len(df_filtered)

filtered_out_rows = len(df) - displayed_rows

remaining_percentage = (
    displayed_rows / len(df) * 100
    if len(df) > 0
    else 0.0
)


result_col1, result_col2, result_col3 = (
    st.columns(3)
)

with result_col1:
    st.metric(
        "Rows shown",
        f"{displayed_rows:,}",
    )

with result_col2:
    st.metric(
        "Rows filtered out",
        f"{filtered_out_rows:,}",
    )

with result_col3:
    st.metric(
        "Rows remaining",
        f"{remaining_percentage:.1f}%",
    )


# ============================================================
# Sorting
# ============================================================


sort_col, sort_direction = st.columns([3, 1])

with sort_col:
    sort_column = st.selectbox(
        "Sort by",
        options=[
            "None",
            *result_ordered_columns,
        ],
        key="sort_column",
    )

with sort_direction:
    descending = st.checkbox(
        "Descending",
        value=False,
        key="sort_descending",
    )


if sort_column != "None":
    df_display = df_filtered.sort_values(
        by=sort_column,
        ascending=not descending,
        na_position="last",
    )
else:
    df_display = df_filtered


# ============================================================
# Data table
# ============================================================


st.dataframe(
    df_display[result_visible_columns],
    width="stretch",
    height=600,
    hide_index=True,
)


# ============================================================
# Plots
# ============================================================


render_plots(
    df_filtered,
    result_column_types,
    result_ordered_columns,
)


# ============================================================
# AI Chat
# ============================================================


st.subheader("AI Chat")

st.caption(
    "Ask questions about the currently displayed data."
)


if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_prompt = st.chat_input(
    "Ask about the data..."
)


if user_prompt:
    st.session_state.chat_messages.append(
        {
            "role": "user",
            "content": user_prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        try:
            # Use exactly the data currently displayed before
            # asking the AI.
            ai_input_df = df_display[
                result_visible_columns
            ].copy()

            # Keep the user informed while the AI generates
            # its query, executes it, and formats the answer.
            with st.spinner("Thinking..."):
                response = run_question(
                    user_prompt,
                    ai_input_df,
                )

            answer = response["answer"]

            st.session_state[AI_QUERY_KEY] = (
                response["query"]
            )

            dashboard_query = response.get(
                "dashboard_query",
                response["query"],
            )

            st.session_state[
                AI_DASHBOARD_QUERY_KEY
            ] = dashboard_query

            st.session_state[
                AI_QUERY_DATASET_KEY
            ] = current_dataset_key

            st.session_state[
                "ai_dashboard_filter_signature"
            ] = None

            st.markdown(answer)

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

            # Rebuild the dashboard using the AI-generated
            # row-selection query and sidebar filters.
            st.rerun()

        except Exception as exc:
            answer = (
                "Sorry, I couldn't answer that question: "
                f"{exc}"
            )

            st.error(answer)

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )