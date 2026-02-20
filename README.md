# Quant trading

A Python toolkit for calculating rolling momentum indicators on stock price data, with support for identifying top performers by momentum on any given date.

## Run the application

Follow the instructions to run the application. 

First clone the repository:

```bash
git clone 
```

Next set up virtual env

```bash
uv venv
```

Install the dependencies 

```bash
uv sync
```

Run the project 

```bash
uv run python src/main.py
```

### CLI Options

```bash
uv run python src/main.py --help
```

| Option | Description | Default |
|--------|-------------|---------|
| `-d`, `--days` | Number of days for rolling momentum calculation | 20 |
| `-t`, `--top_results` | Number of top momentum tickers to display | 5 |

Examples:

```bash
# Use defaults (20-day momentum, top 5)
uv run python src/main.py

# 10-day momentum, top 3 results
uv run python src/main.py -d 10 -t 3

# 50-day momentum, top 10 results
uv run python src/main.py --days 50 --top_results 10
```


## Run test scripts

```bash
uv run pytest tests/ -v
```