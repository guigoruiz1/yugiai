from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import streamlit as st

from AI import run_question

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data")

st.set_page_config(
    page_title="YugiQuery Data Explorer",
    layout="wide",
)


# ============================================================
# Helpers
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


def looks_like_date_column(column_name: str) -> bool:
    """Return True when a column name strongly suggests a date/time field."""
    name = column_name.lower().strip()

    return name in DATE_NAME_HINTS or any(
        name.startswith(f"{hint}_") or name.endswith(f"_{hint}") or f"_{hint}_" in name
        for hint in DATE_NAME_HINTS
    )


def flatten_value(value):
    """
    Flatten tuple/list/set values into individual values.

    Also handles tuple/list representations stored as strings,
    which commonly occurs when reading them back from CSV files.

    Examples:
        1000 -> [1000]
        (1000, 2000) -> [1000, 2000]
        "[1000, 2000]" -> [1000, 2000]
        "(1000, 2000)" -> [1000, 2000]
        "?" -> ["?"]
        None -> []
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

        stripped = value.strip()

        if not stripped:
            return []

        if stripped == "?":
            return ["?"]

        if (
            stripped.startswith("(")
            or stripped.startswith("[")
            or stripped.startswith("{")
        ):
            try:
                parsed = ast.literal_eval(stripped)

                if isinstance(
                    parsed,
                    (tuple, list, set),
                ):
                    return flatten_value(parsed)

            except (
                ValueError,
                SyntaxError,
            ):
                pass

        return [value]

    return [value]


def flatten_series(series: pd.Series) -> pd.Series:
    """
    Flatten tuple/list/set values in a series.

    The resulting series contains one value per individual element.
    The original series is never modified.
    """

    values = []

    for value in series:
        values.extend(flatten_value(value))

    return pd.Series(
        values,
        dtype="object",
    )


def numeric_conversion_score(series: pd.Series) -> float:
    """
    Estimate how safely a series can be interpreted as numeric.

    Tuple/list-valued cells are flattened before scoring.
    """

    flattened = flatten_series(series.dropna())

    if flattened.empty:
        return 0.0

    converted = pd.to_numeric(
        flattened,
        errors="coerce",
    )

    return float(converted.notna().mean())


def datetime_conversion_score(series: pd.Series) -> float:
    """Estimate how safely a series can be interpreted as datetime."""
    non_null = series.dropna()

    if non_null.empty:
        return 0.0

    non_unknown = non_null[non_null.astype(str).str.strip() != "?"]

    if non_unknown.empty:
        return 0.0

    converted = pd.to_datetime(
        non_unknown,
        errors="coerce",
        format="mixed",
    )

    return float(converted.notna().mean())


def infer_column_type(
    series: pd.Series,
    column_name: str,
) -> str:
    """
    Infer a useful display/plotting type for a column.

    Returns:
        numeric
        datetime
        categorical
        text
    """

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    non_null = series.dropna()

    if non_null.empty:
        return "text"

    if looks_like_date_column(column_name):
        date_score = datetime_conversion_score(series)

        if date_score >= 0.70:
            return "datetime"

    numeric_score = numeric_conversion_score(series)

    if numeric_score >= 0.95:
        return "numeric"

    datetime_score = datetime_conversion_score(series)

    if datetime_score >= 0.98:
        return "datetime"

    unique_count = non_null.astype(str).nunique()

    if unique_count < 50:
        return "categorical"

    return "text"


def is_unique_column(series: pd.Series) -> bool:
    """
    Return True when every non-missing value in the column is unique.

    Missing values are ignored when determining uniqueness.
    Literal '?' is treated as a value because it is intentionally
    preserved in the underlying dataset.
    """

    non_null = series.dropna()

    if non_null.empty:
        return False

    return non_null.astype(str).nunique() == len(non_null)


def plotting_numeric_series(series: pd.Series) -> pd.Series:
    """
    Convert a series to numeric for plotting only.

    The original dataframe is never modified.
    """

    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    return values.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )


def plotting_numeric_values(
    series: pd.Series,
) -> pd.Series:
    """
    Flatten a potentially tuple-valued series and convert it to numeric.

    Each individual value inside a tuple/list counts as a separate
    observation.

    Literal '?' and other invalid values are ignored.
    """

    flattened = flatten_series(series)

    values = pd.to_numeric(
        flattened,
        errors="coerce",
    )

    values = values.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )

    return values.dropna()


def plotting_categorical_values(
    series: pd.Series,
) -> pd.Series:
    """
    Flatten a potentially tuple-valued series for categorical plots.

    Missing values and literal '?' are excluded from the plot.
    """

    flattened = flatten_series(series)

    if flattened.empty:
        return flattened

    values = flattened.astype("string").str.strip()

    values = values[values.notna() & values.ne("") & values.ne("?") & values.ne("<NA>")]

    return values


def plotting_datetime_series(series: pd.Series) -> pd.Series:
    """
    Convert a series to datetime for plotting only.

    The original dataframe is never modified.
    """

    return pd.to_datetime(
        series,
        errors="coerce",
        format="mixed",
    )


def is_integer_like(values: pd.Series) -> bool:
    """Return True when all valid values are integer-valued."""

    if values.empty:
        return False

    return bool((values % 1 == 0).all())


def choose_integer_bin_width(
    minimum: int,
    maximum: int,
) -> int:
    """Choose a sensible integer bin width based on the range."""

    value_range = maximum - minimum

    if value_range <= 13:
        return 1

    candidate_widths = [
        1,
        2,
        5,
        10,
        20,
        25,
        50,
        100,
        200,
        250,
        500,
        1000,
        2000,
        5000,
        10000,
        25000,
        50000,
        100000,
        250000,
        500000,
        1000000,
    ]

    suitable = [width for width in candidate_widths if 5 <= value_range / width <= 20]

    if suitable:
        return suitable[0]

    if value_range < 5:
        return 1

    magnitude = 10 ** max(
        0,
        len(str(value_range)) - 1,
    )

    for width in (
        magnitude // 2,
        magnitude,
        magnitude * 2,
        magnitude * 5,
        magnitude * 10,
    ):
        if width >= 1:
            return width

    return 1


def make_numeric_histogram(
    values: pd.Series,
    bin_width: int,
) -> pd.Series:
    """
    Create an integer-aligned histogram using a fixed bin width.

    Bin boundaries are aligned to multiples of bin_width.
    """

    minimum = int(values.min())
    maximum = int(values.max())

    first_edge = (minimum // bin_width) * bin_width

    last_full_start = (maximum // bin_width) * bin_width

    edges = list(
        range(
            first_edge,
            last_full_start + bin_width * 2,
            bin_width,
        )
    )

    categories = pd.cut(
        values,
        bins=edges,
        include_lowest=True,
        right=False,
    )

    counts = categories.value_counts().sort_index()

    lower_bounds = [int(interval.left) for interval in counts.index]

    histogram = pd.Series(
        counts.to_numpy(),
        index=lower_bounds,
        dtype="int64",
    )

    histogram.index.name = "Value"

    return histogram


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


def filter_categorical_rows(
    series: pd.Series,
    selected_values: list[str],
    include_unknown: bool,
) -> pd.Series:
    """
    Return a row mask for a categorical filter.

    A row matches when at least one flattened value is selected.
    Literal '?' is included separately when include_unknown is True.
    Missing values are not treated as matching values.
    """

    selected = set(selected_values)

    if include_unknown:
        selected.add("?")

    if not selected:
        return pd.Series(
            False,
            index=series.index,
        )

    return series.map(
        lambda value: bool(
            set(
                str(item).strip()
                for item in flatten_value(value)
                if str(item).strip()
                not in {
                    "",
                    "<NA>",
                }
            )
            & selected
        )
    )


def filter_numeric_rows(
    series: pd.Series,
    minimum: float,
    maximum: float,
) -> pd.Series:
    """
    Return a row mask for a numeric range filter.

    Tuple/list-valued cells match when any single flattened numeric
    value falls inside the selected range.
    """

    def matches(value) -> bool:
        flattened = flatten_value(value)

        if not flattened:
            return False

        numeric_values = pd.to_numeric(
            pd.Series(
                flattened,
                dtype="object",
            ),
            errors="coerce",
        ).dropna()

        if numeric_values.empty:
            return False

        return bool((numeric_values.ge(minimum) & numeric_values.le(maximum)).any())

    return series.map(matches)


def filter_datetime_rows(
    series: pd.Series,
    minimum: pd.Timestamp,
    maximum: pd.Timestamp,
) -> pd.Series:
    """
    Return a row mask for a date/time range filter.

    Invalid and missing values do not match the selected range.
    """

    converted = pd.to_datetime(
        series,
        errors="coerce",
        format="mixed",
    )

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

    del modified_time
    del file_size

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

    # --------------------------------------------------------
    # Clean column names
    # --------------------------------------------------------

    df.columns = [str(column).strip() for column in df.columns]

    # --------------------------------------------------------
    # Clean string columns
    # --------------------------------------------------------

    unknown_columns: dict[str, str] = {}

    for column in df.columns:

        if not (
            pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
        ):
            continue

        series = df[column].astype("string").str.strip()

        unknown_mask = series.eq("?")

        if unknown_mask.any():

            unknown_column = f"{column}__unknown"

            df[unknown_column] = unknown_mask.fillna(False)

            unknown_columns[column] = unknown_column

        df[column] = series

    # --------------------------------------------------------
    # Infer types without converting original columns
    # --------------------------------------------------------

    column_types: dict[str, str] = {}

    for column in df.columns:

        if column.endswith("__unknown"):
            continue

        column_types[column] = infer_column_type(
            df[column],
            column,
        )

    df.attrs["column_types"] = column_types
    df.attrs["unknown_columns"] = unknown_columns

    return df


# ============================================================
# Find datasets
# ============================================================

if not DATA_DIR.exists():
    st.error(f"Data directory not found: `{DATA_DIR}`")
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
            or path.name.lower().endswith(".csv.bz2")
            or path.name.lower().endswith(".csv.gz")
        )
    ]
)


if not data_files:
    st.error(f"No CSV datasets found in `{DATA_DIR}`.")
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
# Column metadata
# ============================================================

column_types = df.attrs.get(
    "column_types",
    {},
)

unknown_columns = df.attrs.get(
    "unknown_columns",
    {},
)


unknown_helper_cols = set(unknown_columns.values())


visible_columns = [column for column in df.columns if column not in unknown_helper_cols]


# Columns that contain only unique non-missing values are
# retained in the table, but excluded from interactive controls.
unique_columns = {column for column in visible_columns if is_unique_column(df[column])}


numeric_cols = sorted(
    [
        column
        for column, column_type in column_types.items()
        if (column_type == "numeric" and column not in unique_columns)
    ],
    key=str.lower,
)


datetime_cols = sorted(
    [
        column
        for column, column_type in column_types.items()
        if (column_type == "datetime" and column not in unique_columns)
    ],
    key=str.lower,
)


categorical_cols = sorted(
    [
        column
        for column, column_type in column_types.items()
        if (column_type == "categorical" and column not in unique_columns)
    ],
    key=str.lower,
)


text_cols = sorted(
    [
        column
        for column, column_type in column_types.items()
        if (column_type == "text" and column not in unique_columns)
    ],
    key=str.lower,
)


# Numeric columns first, then datetime, categorical, and text.
# Everything is alphabetically ordered within its type.
ordered_columns = [
    *numeric_cols,
    *datetime_cols,
    *categorical_cols,
    *text_cols,
]


# ============================================================
# Dataset information
# ============================================================

with st.expander("Dataset information"):

    info_col1, info_col2, info_col3, info_col4 = st.columns(4)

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
            f"{len(numeric_cols):,}",
        )

    with info_col4:
        st.metric(
            "Date / time",
            f"{len(datetime_cols):,}",
        )

    st.dataframe(
        pd.DataFrame(
            {
                "Column": visible_columns,
                "Type": [
                    column_types.get(
                        column,
                        "unknown",
                    )
                    for column in visible_columns
                ],
                "Missing": [int(df[column].isna().sum()) for column in visible_columns],
                "?": [
                    int(df[column].astype("string").eq("?").sum())
                    for column in visible_columns
                ],
                "Unique": [
                    int(df[column].nunique(dropna=True)) for column in visible_columns
                ],
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ============================================================
# Sidebar filters
# ============================================================

FILTER_NONE = "None"

FILTERS_STATE_KEY = "data_explorer_active_filters"
FILTER_COUNTER_KEY = "data_explorer_filter_counter"
FILTER_ROW_PREFIX = "data_explorer_filter"


filter_type_columns = {
    "Categorical": categorical_cols,
    "Numeric": numeric_cols,
    "Date / time": datetime_cols,
}


# ------------------------------------------------------------
# Initialise filter state
# ------------------------------------------------------------

if FILTERS_STATE_KEY not in st.session_state:
    st.session_state[FILTERS_STATE_KEY] = []

if FILTER_COUNTER_KEY not in st.session_state:
    st.session_state[FILTER_COUNTER_KEY] = 0


# ------------------------------------------------------------
# Helpers for filter widget keys
# ------------------------------------------------------------


def filter_key(
    filter_id: int,
    suffix: str,
) -> str:
    return f"{FILTER_ROW_PREFIX}_{filter_id}_{suffix}"


def create_filter() -> None:
    """Add a new filter row with sensible defaults."""

    # Use .get() so this function is safe even if Streamlit's
    # session state has lost the counter for any reason.
    filter_id = (
        st.session_state.get(
            FILTER_COUNTER_KEY,
            0,
        )
        + 1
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

    available_types = [
        filter_type for filter_type, columns in filter_type_columns.items() if columns
    ]

    if not available_types:
        return

    default_type = available_types[0]
    default_column = filter_type_columns[default_type][0]

    st.session_state[
        filter_key(
            filter_id,
            "type",
        )
    ] = default_type

    st.session_state[
        filter_key(
            filter_id,
            "column",
        )
    ] = default_column


def remove_filter(filter_id: int) -> None:
    """Remove one filter row."""

    active_ids = [
        current_id
        for current_id in st.session_state.get(
            FILTERS_STATE_KEY,
            [],
        )
        if current_id != filter_id
    ]

    st.session_state[FILTERS_STATE_KEY] = active_ids


def reset_filters() -> None:
    """Remove all active filters."""

    st.session_state[FILTERS_STATE_KEY] = []


# ------------------------------------------------------------
# Sidebar UI
# ------------------------------------------------------------

with st.sidebar:

    st.header("Filters")

    filter_button_col1, filter_button_col2 = st.columns(2)

    with filter_button_col1:

        if st.button(
            "Add Filter",
            use_container_width=True,
        ):
            create_filter()
            st.rerun()

    with filter_button_col2:

        if st.button(
            "Reset",
            use_container_width=True,
        ):
            reset_filters()
            st.rerun()

    available_filter_types = [
        filter_type for filter_type, columns in filter_type_columns.items() if columns
    ]

    # --------------------------------------------------------
    # Filter rows
    # --------------------------------------------------------

    for filter_id in st.session_state.get(
        FILTERS_STATE_KEY,
        [],
    ):

        st.markdown("---")

        row_col1, row_col2 = st.columns([5, 1])

        type_key = filter_key(
            filter_id,
            "type",
        )

        column_key = filter_key(
            filter_id,
            "column",
        )

        current_type = st.session_state.get(
            type_key,
            (available_filter_types[0] if available_filter_types else FILTER_NONE),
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
            (available_columns[0] if available_columns else FILTER_NONE),
        )

        if current_column not in available_columns:
            current_column = available_columns[0] if available_columns else FILTER_NONE

            st.session_state[column_key] = current_column

        with row_col1:

            selected_type = st.selectbox(
                "Type",
                options=available_filter_types,
                key=type_key,
            )

            # Changing the type changes the valid column list.
            # If the previous column is not available, reset it
            # to the first column of the new type.
            type_columns = filter_type_columns[selected_type]

            if st.session_state.get(column_key) not in type_columns:
                st.session_state[column_key] = type_columns[0]

            selected_column = st.selectbox(
                "Column",
                options=type_columns,
                key=column_key,
            )

        with row_col2:

            st.markdown(
                "<br>",
                unsafe_allow_html=True,
            )

            if st.button(
                "✕",
                key=filter_key(
                    filter_id,
                    "remove",
                ),
                help="Remove this filter",
                use_container_width=True,
            ):
                remove_filter(filter_id)
                st.rerun()

        # ----------------------------------------------------
        # Categorical filter control
        # ----------------------------------------------------

        if selected_type == "Categorical":

            categorical_values = plotting_categorical_values(df[selected_column])

            categorical_options = sorted(
                categorical_values.unique().tolist(),
                key=str.lower,
            )

            values_key = filter_key(
                filter_id,
                f"values_{selected_column}",
            )

            unknown_key = filter_key(
                filter_id,
                f"unknown_{selected_column}",
            )

            valid_selected_values = [
                value
                for value in st.session_state.get(
                    values_key,
                    [],
                )
                if value in categorical_options
            ]

            st.session_state[values_key] = valid_selected_values

            selected_values = st.multiselect(
                "Values",
                options=categorical_options,
                key=values_key,
            )

            has_unknown_values = bool(
                df[selected_column].astype("string").eq("?").any()
            )

            if has_unknown_values:

                st.checkbox(
                    "Include unknown (?)",
                    value=False,
                    key=unknown_key,
                )

        # ----------------------------------------------------
        # Numeric filter control
        # ----------------------------------------------------

        elif selected_type == "Numeric":

            numeric_values = plotting_numeric_values(df[selected_column])

            if numeric_values.empty:

                st.info("No valid numeric values available.")

            else:

                numeric_min = int(numeric_values.min() // 1)

                numeric_max = int(-(-numeric_values.max() // 1))

                range_key = filter_key(
                    filter_id,
                    f"range_{selected_column}",
                )

                existing_range = st.session_state.get(range_key)

                if (
                    not isinstance(existing_range, tuple)
                    or len(existing_range) != 2
                    or existing_range[0] < numeric_min
                    or existing_range[1] > numeric_max
                ):
                    st.session_state[range_key] = (
                        numeric_min,
                        numeric_max,
                    )

                if numeric_min == numeric_max:

                    st.number_input(
                        "Value",
                        min_value=numeric_min,
                        max_value=numeric_max,
                        value=numeric_min,
                        step=1,
                        disabled=True,
                        key=filter_key(
                            filter_id,
                            f"value_{selected_column}",
                        ),
                    )

                else:

                    st.slider(
                        "Range",
                        min_value=numeric_min,
                        max_value=numeric_max,
                        value=(
                            numeric_min,
                            numeric_max,
                        ),
                        step=1,
                        key=range_key,
                    )

        # ----------------------------------------------------
        # Date/time filter control
        # ----------------------------------------------------

        elif selected_type == "Date / time":

            datetime_values = plotting_datetime_series(df[selected_column]).dropna()

            if datetime_values.empty:

                st.info("No valid date/time values available.")

            else:

                datetime_min = datetime_values.min().date()
                datetime_max = datetime_values.max().date()

                dates_key = filter_key(
                    filter_id,
                    f"dates_{selected_column}",
                )

                existing_dates = st.session_state.get(dates_key)

                if (
                    not isinstance(existing_dates, tuple)
                    or len(existing_dates) != 2
                    or existing_dates[0] < datetime_min
                    or existing_dates[1] > datetime_max
                ):
                    st.session_state[dates_key] = (
                        datetime_min,
                        datetime_max,
                    )

                datetime_range = st.date_input(
                    "Range",
                    value=(
                        datetime_min,
                        datetime_max,
                    ),
                    min_value=datetime_min,
                    max_value=datetime_max,
                    key=dates_key,
                )

                if not isinstance(
                    datetime_range,
                    tuple,
                ):

                    st.session_state[dates_key] = (
                        datetime_range,
                        datetime_range,
                    )

                elif len(datetime_range) == 1:

                    st.session_state[dates_key] = (
                        datetime_range[0],
                        datetime_range[0],
                    )


# ============================================================
# Apply filters
# ============================================================

filter_mask = pd.Series(
    True,
    index=df.index,
)


for filter_id in st.session_state.get(
    FILTERS_STATE_KEY,
    [],
):

    type_key = filter_key(
        filter_id,
        "type",
    )

    column_key = filter_key(
        filter_id,
        "column",
    )

    filter_type = st.session_state.get(type_key)

    filter_column = st.session_state.get(column_key)

    if (
        filter_type not in filter_type_columns
        or filter_column
        not in filter_type_columns.get(
            filter_type,
            [],
        )
        or filter_column not in df.columns
    ):
        continue

    # --------------------------------------------------------
    # Categorical filter
    # --------------------------------------------------------

    if filter_type == "Categorical":

        values_key = filter_key(
            filter_id,
            f"values_{filter_column}",
        )

        unknown_key = filter_key(
            filter_id,
            f"unknown_{filter_column}",
        )

        selected_values = st.session_state.get(
            values_key,
            [],
        )

        include_unknown = st.session_state.get(
            unknown_key,
            False,
        )

        # An empty categorical filter is inactive.
        if selected_values or include_unknown:

            filter_mask &= filter_categorical_rows(
                df[filter_column],
                selected_values,
                include_unknown,
            )

    # --------------------------------------------------------
    # Numeric filter
    # --------------------------------------------------------

    elif filter_type == "Numeric":

        range_key = filter_key(
            filter_id,
            f"range_{filter_column}",
        )

        value_key = filter_key(
            filter_id,
            f"value_{filter_column}",
        )

        if range_key in st.session_state:

            numeric_range = st.session_state[range_key]

            if isinstance(numeric_range, tuple) and len(numeric_range) == 2:

                numeric_min, numeric_max = numeric_range

                filter_mask &= filter_numeric_rows(
                    df[filter_column],
                    float(numeric_min),
                    float(numeric_max),
                )

        elif value_key in st.session_state:

            numeric_value = st.session_state[value_key]

            filter_mask &= filter_numeric_rows(
                df[filter_column],
                float(numeric_value),
                float(numeric_value),
            )

    # --------------------------------------------------------
    # Date/time filter
    # --------------------------------------------------------

    elif filter_type == "Date / time":

        dates_key = filter_key(
            filter_id,
            f"dates_{filter_column}",
        )

        datetime_range = st.session_state.get(dates_key)

        if isinstance(datetime_range, tuple) and len(datetime_range) == 2:

            datetime_min, datetime_max = datetime_range

            minimum_timestamp = pd.Timestamp(datetime_min)

            maximum_timestamp = (
                pd.Timestamp(datetime_max)
                + pd.Timedelta(days=1)
                - pd.Timedelta(nanoseconds=1)
            )

            filter_mask &= filter_datetime_rows(
                df[filter_column],
                minimum_timestamp,
                maximum_timestamp,
            )


df_filtered = df.loc[filter_mask].copy()


# ============================================================
# Results
# ============================================================

st.subheader("Results")


displayed_rows = len(df_filtered)

filtered_out_rows = len(df) - displayed_rows

remaining_percentage = displayed_rows / len(df) * 100 if len(df) > 0 else 0.0


result_col1, result_col2, result_col3 = st.columns(3)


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
            *ordered_columns,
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
    df_display[visible_columns],
    width="stretch",
    height=600,
    hide_index=True,
)


# ============================================================
# Plots
# ============================================================

st.subheader("Plots")


plot_col1, plot_col2 = st.columns(2)


with plot_col1:

    plot_x = st.selectbox(
        "X axis",
        options=ordered_columns,
        key="plot_x",
    )


with plot_col2:

    plot_y_options = [
        "None → Histogram",
        *numeric_cols,
    ]

    plot_y = st.selectbox(
        "Y axis",
        options=plot_y_options,
        key="plot_y",
    )


if plot_x:

    try:

        # ====================================================
        # Histogram / frequency plot
        # ====================================================

        if plot_y == "None → Histogram":

            column_type = column_types.get(
                plot_x,
                "text",
            )

            series = df_filtered[plot_x]

            # ------------------------------------------------
            # Numeric histogram
            # ------------------------------------------------

            if column_type == "numeric":

                numeric_values = plotting_numeric_values(series)

                if numeric_values.empty:

                    st.info("There are no valid numeric values " "available to plot.")

                else:

                    minimum = int(numeric_values.min())
                    maximum = int(numeric_values.max())

                    integer_values = is_integer_like(numeric_values)

                    value_range = maximum - minimum

                    if integer_values and value_range <= 13:

                        histogram = (
                            numeric_values.round()
                            .astype("int64")
                            .value_counts()
                            .sort_index()
                        )

                        histogram.index.name = plot_x

                        st.bar_chart(
                            histogram,
                        )

                        st.caption(
                            f"Histogram: one bar per integer value "
                            f"from {minimum} to {maximum}."
                        )

                    else:

                        default_width = choose_integer_bin_width(
                            minimum,
                            maximum,
                        )

                        candidate_widths = [
                            1,
                            2,
                            5,
                            10,
                            20,
                            25,
                            50,
                            100,
                            200,
                            250,
                            500,
                            1000,
                            2000,
                            5000,
                            10000,
                            25000,
                            50000,
                            100000,
                            250000,
                            500000,
                            1000000,
                        ]

                        valid_widths = [
                            width
                            for width in candidate_widths
                            if width <= max(candidate_widths)
                        ]

                        if default_width not in valid_widths:
                            valid_widths.append(default_width)

                        valid_widths = sorted(set(valid_widths))

                        if integer_values:

                            bin_width = st.select_slider(
                                "Bin width",
                                options=valid_widths,
                                value=default_width,
                                key=(f"plot_bin_width_" f"{plot_x}"),
                            )

                        else:

                            bin_width = st.number_input(
                                "Bin width",
                                min_value=0.000001,
                                value=float(default_width),
                                step=1.0,
                                key=(f"plot_bin_width_" f"{plot_x}"),
                            )

                        histogram = make_numeric_histogram(
                            numeric_values,
                            int(bin_width),
                        )

                        st.bar_chart(
                            histogram,
                        )

                        st.caption(f"Histogram with a bin width of " f"{bin_width:g}.")

            # ------------------------------------------------
            # Datetime frequency plot
            # ------------------------------------------------

            elif column_type == "datetime":

                datetime_values = plotting_datetime_series(series).dropna()

                if datetime_values.empty:

                    st.info("There are no valid date/time values " "available to plot.")

                else:

                    (
                        counts,
                        frequency_label,
                    ) = make_datetime_frequency(datetime_values)

                    st.bar_chart(
                        counts,
                    )

                    st.caption(f"Frequency by " f"{frequency_label.lower()}.")

            # ------------------------------------------------
            # Categorical / text frequency plot
            # ------------------------------------------------

            else:

                values = plotting_categorical_values(series)

                counts = values.value_counts().head(50)

                if counts.empty:

                    st.info("There are no values available " "to plot.")

                else:

                    st.bar_chart(
                        counts,
                    )

                    st.caption("Frequency of values.")

        # ====================================================
        # X vs Y plot
        # ====================================================

        else:

            x_type = column_types.get(
                plot_x,
                "text",
            )

            y_type = column_types.get(
                plot_y,
                "text",
            )

            if y_type != "numeric":

                st.info("The Y axis must be a numeric column.")

            else:

                chart_data = df_filtered[[plot_x, plot_y]].copy()

                if x_type == "numeric":

                    chart_data[plot_x] = plotting_numeric_series(chart_data[plot_x])

                elif x_type == "datetime":

                    chart_data[plot_x] = plotting_datetime_series(chart_data[plot_x])

                chart_data[plot_y] = plotting_numeric_series(chart_data[plot_y])

                chart_data = chart_data.dropna(
                    subset=[
                        plot_x,
                        plot_y,
                    ]
                )

                if chart_data.empty:

                    st.info(
                        "There are no valid values to plot " "for this combination."
                    )

                elif x_type == "numeric":

                    st.scatter_chart(
                        chart_data,
                        x=plot_x,
                        y=plot_y,
                    )

                    st.caption(
                        f"2D scatter plot: " f"{len(chart_data):,} " "valid X/Y pairs."
                    )

                elif x_type == "datetime":

                    chart_data = chart_data.sort_values(by=plot_x)

                    st.line_chart(
                        chart_data,
                        x=plot_x,
                        y=plot_y,
                    )

                    st.caption(
                        f"Time-series plot: " f"{len(chart_data):,} " "valid X/Y pairs."
                    )

                else:

                    grouped = (
                        chart_data.groupby(
                            plot_x,
                            observed=True,
                        )[plot_y]
                        .mean()
                        .sort_values(ascending=False)
                        .head(50)
                    )

                    if grouped.empty:

                        st.info(
                            "There are no numeric values " "available for this plot."
                        )

                    else:

                        st.bar_chart(
                            grouped,
                        )

                        st.caption(
                            f"Mean {plot_y} by {plot_x}, "
                            "showing the 50 highest categories."
                        )

    except Exception as exc:

        st.warning(f"Could not create plot: {exc}")


# ============================================================
# AI Chat
# ============================================================

st.subheader("AI Chat")

st.caption("Ask questions about the currently displayed data.")


if "chat_messages" not in st.session_state:

    st.session_state.chat_messages = []


for message in st.session_state.chat_messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


user_prompt = st.chat_input("Ask about the data...")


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

            response = run_question(
                user_prompt,
                df_display,
            )

            answer = response["answer"]

            st.markdown(answer)

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

        except Exception as exc:

            answer = f"Sorry, I couldn't answer that question: {exc}"

            st.error(answer)

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )
