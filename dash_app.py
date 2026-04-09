import pandas as pd
from pathlib import Path
import json

from dash import Dash, dcc, html, dash_table, Input, Output, State
import plotly.express as px

DATA_DIR = Path("data")
PRESET_FILE = Path("presets.json")

app = Dash(__name__)


# ---------- Helpers ----------
def list_files():
    return [f.name for f in DATA_DIR.glob("*.bz2")]


def load_df(filename):
    df = pd.read_csv(DATA_DIR / filename)

    print(df.info())

    # --- Detect and clean numeric-like columns with "?" ---
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().astype(str)
            if sample.str.contains(r"^\s*[\d\.\-]+\s*$|\?", regex=True).mean() > 0.8:
                df[f"{col}_unknown"] = df[col] == "?"
                df[col] = df[col].astype(str).str.replace(r"[^\d\.\-]", "", regex=True)
                df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- datetime parsing ---
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="ignore")

    return df


def detect_types(df):
    numeric = df.select_dtypes("number").columns.tolist()
    datetime_cols = df.select_dtypes("datetime").columns.tolist()
    text = df.select_dtypes(exclude=["number", "datetime"]).columns.tolist()

    categorical = [c for c in text if df[c].nunique() < 50]
    free_text = [c for c in text if c not in categorical]

    return numeric, datetime_cols, categorical, free_text


# ---------- Layout ----------
app.layout = html.Div(
    [
        html.H2("Data Explorer v2"),
        dcc.Dropdown(
            id="file",
            options=[{"label": f, "value": f} for f in list_files()],
            value=list_files()[0],
        ),
        html.Div(id="filters"),
        dash_table.DataTable(
            id="table", page_size=15, sort_action="native", filter_action="native"
        ),
        html.Div(
            [
                dcc.Dropdown(
                    id="plot_type",
                    options=[
                        {"label": "Auto", "value": "auto"},
                        {"label": "Histogram", "value": "hist"},
                        {"label": "Scatter", "value": "scatter"},
                        {"label": "Time series", "value": "time"},
                    ],
                    value="auto",
                ),
                dcc.Dropdown(id="x"),
                dcc.Dropdown(id="y", placeholder="Optional Y"),
                dcc.Graph(id="plot"),
            ]
        ),
    ]
)


# ---------- Filters UI ----------
@app.callback(Output("filters", "children"), Input("file", "value"))
def make_filters(file):
    df = load_df(file)
    numeric, datetime_cols, categorical, free_text = detect_types(df)

    controls = []

    for col in numeric:
        controls.append(
            html.Div(
                [
                    html.Label(col),
                    dcc.RangeSlider(
                        id=f"filter-{col}",
                        min=float(df[col].min()),
                        max=float(df[col].max()),
                        value=[float(df[col].min()), float(df[col].max())],
                    ),
                ]
            )
        )

    for col in datetime_cols:
        controls.append(
            html.Div(
                [
                    html.Label(col),
                    dcc.DatePickerRange(
                        id=f"filter-{col}",
                        start_date=df[col].min(),
                        end_date=df[col].max(),
                    ),
                ]
            )
        )

    for col in categorical:
        controls.append(
            html.Div(
                [
                    html.Label(col),
                    dcc.Dropdown(
                        id=f"filter-{col}",
                        options=[
                            {"label": v, "value": v} for v in df[col].dropna().unique()
                        ],
                        multi=True,
                    ),
                ]
            )
        )

    for col in free_text:
        controls.append(
            html.Div([html.Label(col), dcc.Input(id=f"filter-{col}", type="text")])
        )

    return controls


# ---------- Table + axes ----------
@app.callback(
    Output("table", "data"),
    Output("table", "columns"),
    Output("x", "options"),
    Output("y", "options"),
    Input("file", "value"),
)
def update_table(file):
    df = load_df(file)
    numeric, datetime_cols, *_ = detect_types(df)

    cols = [{"name": c, "id": c} for c in df.columns]

    axis_options = [{"label": c, "value": c} for c in df.columns]

    return df.to_dict("records"), cols, axis_options, axis_options


# ---------- Plot ----------
@app.callback(
    Output("plot", "figure"),
    Input("table", "derived_virtual_data"),
    Input("x", "value"),
    Input("y", "value"),
    Input("plot_type", "value"),
)
def update_plot(rows, x, y, plot_type):

    if not rows or not x:
        return {}

    df = pd.DataFrame(rows)

    for col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="ignore")

    numeric, datetime_cols, *_ = detect_types(df)

    # auto logic
    if plot_type == "auto":
        if x in datetime_cols and y:
            plot_type = "time"
        elif not y:
            plot_type = "hist"
        else:
            plot_type = "scatter"

    if plot_type == "hist":
        color_col = f"{x}_unknown" if f"{x}_unknown" in df.columns else None
        return px.histogram(df, x=x, nbins=30, color=color_col)

    elif plot_type == "scatter" and y:
        return px.scatter(df, x=x, y=y)

    elif plot_type == "time" and x in datetime_cols:
        df = df.sort_values(x)

        if y:
            return px.line(df, x=x, y=y)
        else:
            counts = df.groupby(x).size().reset_index(name="count")
            return px.line(counts, x=x, y="count")

    return {}


# ---------- Run ----------
app.run(debug=True)
