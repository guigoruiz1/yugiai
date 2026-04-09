import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import json

# ---------- Config ----------
DATA_DIR = Path("data")
PRESET_FILE = Path("presets.json")

st.set_page_config(layout="wide")
st.title("Data Explorer v2")

# ---------- File selection ----------
files = list(sorted(DATA_DIR.glob("*.bz2")))
file = st.selectbox("Select data file", files)


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)

    print(df.info())

    # --- Detect and clean numeric-like columns with "?" ---
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().astype(str)
            # numeric-like if mostly numbers or "?"
            if sample.str.contains(r"^\s*[\d\.\-]+\s*$|\?", regex=True).mean() > 0.8:
                # mark unknowns
                df[f"{col}_unknown"] = df[col] == "?"
                # clean numeric part
                df[col] = df[col].astype(str).str.replace(r"[^\d\.\-]", "", regex=True)
                df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- datetime parsing ---
    for col in df.columns:
        # Only try parse if not already numeric
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="ignore")

    return df


df = load_data(file)

# ---------- Detect column types ----------

# Only include columns that are numeric and not datetime, and exclude known datetime columns
datetime_candidates = [
    c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])
]
datetime_cols = [c for c in datetime_candidates]
# Explicitly ensure 'TCG debut' and 'OCG debut' are treated as datetime
for dt_col in ["TCG debut", "OCG debut"]:
    if dt_col in df.columns and dt_col not in datetime_cols:
        datetime_cols.append(dt_col)
numeric_cols = [
    c
    for c in df.select_dtypes(include="number").columns
    if not pd.api.types.is_datetime64_any_dtype(df[c])
    and c not in ["TCG debut", "OCG debut"]
]
text_cols = df.select_dtypes(exclude=["number", "datetime"]).columns.tolist()

# Include _unknown columns for numeric columns
numeric_unknown_cols = [
    f"{col}_unknown" for col in numeric_cols if f"{col}_unknown" in df.columns
]

categorical_cols = [c for c in text_cols if df[c].nunique() < 50]
free_text_cols = [c for c in text_cols if c not in categorical_cols]

# ---------- Filters ----------
st.sidebar.header("Filters")

filters = {}


# numeric
import math

unknown_filters = {}
for col in numeric_cols:
    min_val, max_val = float(df[col].min()), float(df[col].max())
    if math.isnan(min_val) or math.isnan(max_val) or min_val >= max_val:
        st.sidebar.warning(f"Column '{col}' has no valid numeric range for filtering.")
        continue
    filters[col] = st.sidebar.slider(col, min_val, max_val, (min_val, max_val))
    unk_col = f"{col}_unknown"
    if unk_col in df.columns:
        include_unknown = st.sidebar.checkbox(
            f"Include unknown {col}", True, key=f"unk_{col}"
        )
        unknown_filters[col] = include_unknown

# datetime
for col in datetime_cols:
    min_val, max_val = df[col].min(), df[col].max()
    # Check for valid datetime values (not NaT/NaN and are pd.Timestamp/date)
    if (
        pd.isnull(min_val)
        or pd.isnull(max_val)
        or not hasattr(min_val, "to_pydatetime")
        or not hasattr(max_val, "to_pydatetime")
    ):
        st.sidebar.warning(f"Column '{col}' has no valid date range for filtering.")
        continue
    # Convert to date for Streamlit
    min_date = min_val.to_pydatetime().date()
    max_date = max_val.to_pydatetime().date()
    filters[col] = st.sidebar.date_input(col, (min_date, max_date))

# categorical
for col in categorical_cols:
    filters[col] = st.sidebar.multiselect(col, df[col].dropna().unique())

# free text
for col in free_text_cols:
    filters[col] = st.sidebar.text_input(f"Search {col}")

# ---------- Apply filters ----------
df_filtered = df.copy()

for col, val in filters.items():
    # apply unknown filters for numeric columns
    if col in numeric_cols and col in unknown_filters:
        unk_col = f"{col}_unknown"
        if not unknown_filters[col] and unk_col in df_filtered.columns:
            df_filtered = df_filtered[~df_filtered[unk_col]]

    if col in numeric_cols:
        low, high = val
        df_filtered = df_filtered[
            (df_filtered[col] >= low) & (df_filtered[col] <= high)
        ]

    elif col in datetime_cols:
        if isinstance(val, tuple) and len(val) == 2:
            start, end = pd.to_datetime(val[0]), pd.to_datetime(val[1])
            df_filtered = df_filtered[
                (df_filtered[col] >= start) & (df_filtered[col] <= end)
            ]

    elif col in categorical_cols:
        if val:
            df_filtered = df_filtered[df_filtered[col].isin(val)]

    elif col in free_text_cols:
        if val:
            df_filtered = df_filtered[
                df_filtered[col].astype(str).str.contains(val, case=False, na=False)
            ]

# ---------- Sorting ----------
sort_col = st.selectbox("Sort by", df_filtered.columns)
ascending = st.checkbox("Ascending", True)

df_filtered = df_filtered.sort_values(sort_col, ascending=ascending)

st.write(f"Rows: {len(df_filtered)}")
st.dataframe(df_filtered, use_container_width=True)

# ---------- Plots ----------
st.subheader("Plots")

num_plots = st.slider("Number of plots", 1, 3, 1)

for i in range(num_plots):

    st.markdown(f"### Plot {i+1}")

    plot_type = st.selectbox(
        f"Plot type {i}",
        ["Auto", "Histogram", "Scatter", "Time series"],
        key=f"type{i}",
    )

    col1, col2 = st.columns(2)

    with col1:
        x = st.selectbox(f"X{i}", df_filtered.columns, key=f"x{i}")

    with col2:
        y = st.selectbox(
            f"Y{i} (optional)", ["None"] + list(df_filtered.columns), key=f"y{i}"
        )

    fig = None

    # ---------- Auto logic ----------
    if plot_type == "Auto":
        if x in datetime_cols and y != "None":
            plot_type = "Time series"
        elif y == "None":
            plot_type = "Histogram"
        else:
            plot_type = "Scatter"

    # ---------- Plot selection ----------
    if plot_type == "Histogram":
        color_col = f"{x}_unknown" if f"{x}_unknown" in df_filtered.columns else None
        fig = px.histogram(df_filtered, x=x, nbins=30, color=color_col)

    elif plot_type == "Scatter" and y != "None":
        fig = px.scatter(df_filtered, x=x, y=y)

    elif plot_type == "Time series" and x in datetime_cols:
        df_sorted = df_filtered.sort_values(x)

        if y != "None":
            fig = px.line(df_sorted, x=x, y=y)
        else:
            counts = df_sorted.groupby(x).size().reset_index(name="count")
            fig = px.line(counts, x=x, y="count")

    if fig:
        st.plotly_chart(fig, use_container_width=True)

# ---------- Presets ----------
st.sidebar.header("Presets")


def load_presets():
    if PRESET_FILE.exists():
        return json.loads(PRESET_FILE.read_text())
    return {}


def save_presets(p):
    PRESET_FILE.write_text(json.dumps(p, indent=2))


presets = load_presets()

preset_name = st.sidebar.text_input("Preset name")

if st.sidebar.button("Save preset") and preset_name:
    presets[preset_name] = filters
    save_presets(presets)


selected_preset = st.sidebar.selectbox("Load preset", [""] + list(presets.keys()))

if selected_preset:
    st.sidebar.write("Preset loaded (manual reapply if needed)")


# ================== AI Chat Interface ==================
st.markdown("---")
st.header("AI Chat")


# --- AI integration ---
from AI import run_question


# Store the last AI DataFrame result in session state
def get_ai_response(message: str) -> str:
    try:
        response = run_question(message, df_filtered)
        # If run_question returns a DataFrame, store it for display
        if isinstance(response, tuple) and len(response) == 2:
            answer, ai_df = response
            st.session_state["ai_result_df"] = ai_df
            return answer
        elif isinstance(response, pd.DataFrame):
            st.session_state["ai_result_df"] = response
            return "See below for the AI-generated DataFrame."
        elif response is None:
            return "No answer could be generated for your question."
        else:
            st.session_state["ai_result_df"] = None
            return response
    except Exception as e:
        st.session_state["ai_result_df"] = None
        return f"AI error: {e}"


# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Chat display area
chat_container = st.container()
with chat_container:
    for chat in st.session_state.chat_history:
        if chat["role"] == "user":
            st.markdown(f"**You:** {chat['content']}")
        else:
            st.markdown(f"**AI:** {chat['content']}")

# User input and send button
with st.form(key="chat_form", clear_on_submit=True):
    user_message = st.text_input("Type your message", key="user_message")
    send_clicked = st.form_submit_button("Send")

if send_clicked and user_message.strip():
    # Append user message
    st.session_state.chat_history.append({"role": "user", "content": user_message})
    ai_response = get_ai_response(user_message)
    st.session_state.chat_history.append({"role": "ai", "content": ai_response})

# Show the AI's DataFrame result if available
if "ai_result_df" in st.session_state and st.session_state["ai_result_df"] is not None:
    st.markdown("#### AI Result DataFrame")
    st.dataframe(st.session_state["ai_result_df"], use_container_width=True)
