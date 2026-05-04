# YugiAI

YugiAI is a Python AI-powered data exploration tool for Yu-Gi-Oh card datasets. It is an experimental early-stage project with a natural-language query layer built on pandas, Plotly, and yugiquery, backed by NVIDIA/OpenAI models and an interactive web UI.

## Stack

- Python
- pandas
- Plotly
- Streamlit
- Dash
- python-dotenv
- yugiquery
- NVIDIA/OpenAI model backend

## Features

- Natural-language querying over card data
- Interactive filtering and plotting
- AI-assisted question answering
- Experimental query safety and fallback logic
- Test coverage for query-building rules

## Project Structure

- `AI.py`: core AI query and validation logic
- `streamlit_app.py`: Streamlit interface
- `dash_app.py`: Dash interface
- `tests/`: unit tests for query behavior
- `data/`: local dataset storage

## Requirements

- Python 3.10+
- An `API_KEY` entry in `key.env`
- Local dataset files in `data/`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas plotly streamlit dash python-dotenv openai yugiquery
```

## Run

Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

Or run the Dash app:

```bash
python dash_app.py
```

## Tests

```bash
python -m unittest discover -s tests
```

## Notes

- The project is still experimental.
- The UI stack is currently split between Streamlit and Dash, but the long-term plan is to keep a single web interface.