import argparse

from pathlib import Path
from typing import Self
import pandas as pd
from abc import ABC, abstractmethod


class IMomentumAnalyzer(ABC):
    @property
    @abstractmethod
    def data(self) -> pd.DataFrame: ...

    @property
    @abstractmethod
    def momentum_data(self) -> pd.DataFrame: ...

    @property
    @abstractmethod
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]: ...

    @property
    @abstractmethod
    def tickers(self) -> list[str]: ...

    @abstractmethod
    def load_data(self, filepath: str | Path) -> Self: ...

    @abstractmethod
    def compute_momentum(self, window: int | None = None) -> Self: ...

    @abstractmethod
    def get_top_tickers(
        self, target_date: str | pd.Timestamp, n: int = 5
    ) -> pd.DataFrame: ...

    @abstractmethod
    def get_momentum_for_ticker(self, ticker: str) -> pd.DataFrame: ...


class MomentumAnalyzer(IMomentumAnalyzer):
    """Analyzes stock momentum from price data."""

    def __init__(self, filepath: str | Path | None = None, window: int = 20):
        """Initialize the analyzer.

        Args:
            filepath: Path to CSV file with columns: date, ticker, close_price
            window: Number of trading days for momentum calculation (default: 20)
        """
        self.window = window
        self._data: pd.DataFrame | None = None
        self._momentum_data: pd.DataFrame | None = None

        if filepath is not None:
            self.load_data(filepath)

    @property
    def data(self) -> pd.DataFrame:
        """Raw price data."""
        if self._data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        return self._data

    @property
    def momentum_data(self) -> pd.DataFrame:
        """Price data with momentum computed."""
        if self._momentum_data is None:
            raise ValueError("Momentum not computed. Call compute_momentum() first.")
        return self._momentum_data

    @property
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return the date range of the loaded data."""
        return self.data["date"].min(), self.data["date"].max()

    @property
    def tickers(self) -> list[str]:
        """Return list of unique tickers."""
        return sorted(self.data["ticker"].unique().tolist())

    def load_data(self, filepath: str | Path) -> Self:
        """Load stock price data from CSV file.

        Args:
            filepath: Path to CSV file with columns: date, ticker, close_price

        Returns:
            Self for method chaining
        """
        df = pd.read_csv(filepath)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["date", "ticker"]).reset_index(drop=True)
        self._data = df
        self._momentum_data = None
        return self

    def compute_momentum(self, window: int | None = None) -> Self:
        """Compute rolling momentum for each ticker.

        Momentum is defined as: (price_today / price_n_days_ago) - 1

        Args:
            window: Number of trading days (uses instance default if not provided)

        Returns:
            Self for method chaining
        """
        if window is not None:
            self.window = window

        df = self.data.copy()
        df = df.sort_values(["ticker", "date"])

        df["price_n_days_ago"] = df.groupby("ticker")["close_price"].shift(self.window)
        df["momentum"] = (df["close_price"] / df["price_n_days_ago"]) - 1

        df = df.drop(columns=["price_n_days_ago"])
        self._momentum_data = df.sort_values(["date", "ticker"]).reset_index(drop=True)
        return self

    def get_top_tickers(
        self, target_date: str | pd.Timestamp, n: int = 5
    ) -> pd.DataFrame:
        """Get top N tickers by momentum for a given date.

        Args:
            target_date: Date to query (string 'YYYY-MM-DD' or Timestamp)
            n: Number of top tickers to return (default: 5)

        Returns:
            DataFrame with top N tickers sorted by momentum (descending),
            containing columns: ticker, momentum

        Raises:
            ValueError: If target_date is not found in the data
        """
        target_date = pd.to_datetime(target_date)
        df = self.momentum_data

        date_data = df[df["date"] == target_date].copy()

        if date_data.empty:
            available_dates = df["date"].dt.strftime("%Y-%m-%d").unique()
            raise ValueError(
                f"Date {target_date.strftime('%Y-%m-%d')} not found in data. "
                f"Available date range: {available_dates.min()} to {available_dates.max()}"
            )

        valid_momentum = date_data[date_data["momentum"].notna()]

        if valid_momentum.empty:
            return pd.DataFrame(columns=["ticker", "momentum"])

        return valid_momentum.nlargest(n, "momentum")[
            ["ticker", "momentum"]
        ].reset_index(drop=True)

    def get_momentum_for_ticker(self, ticker: str) -> pd.DataFrame:
        """Get momentum history for a specific ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            DataFrame with date, close_price, momentum for the ticker
        """
        df = self.momentum_data
        ticker_data = df[df["ticker"] == ticker][["date", "close_price", "momentum"]]
        if ticker_data.empty:
            raise ValueError(f"Ticker '{ticker}' not found in data.")
        return ticker_data.reset_index(drop=True)


def main():
    """Main entry point demonstrating momentum analysis."""
    data_path = Path(__file__).parent.parent / "static" / "stock_prices_1.csv"

    # Cli arguments
    parser = argparse.ArgumentParser(
        description="Stock market data, rolling momentum calculations"
    )
    parser.add_argument(
        "-d",
        "--days",
        type=int,
        default=20,
        help="Total number of days for which we want to check the rolling momentum",
    )
    parser.add_argument(
        "-t",
        "--top_results",
        type=int,
        default=5,
        help="The total number of top momentum",
    )
    args = parser.parse_args()

    window = args.days
    top_results = args.top_results

    print("Loading stock data...")
    analyzer = MomentumAnalyzer(data_path, window=window)
    print(f"Loaded {len(analyzer.data):,} records for {len(analyzer.tickers)} tickers")
    print(
        f"Date range: {analyzer.date_range[0].date()} to {analyzer.date_range[1].date()}"
    )

    print(f"\nComputing {window}-day rolling momentum...")
    analyzer.compute_momentum()

    sample_date = "2024-06-14"
    print(f"\nTop {top_results} tickers by momentum on {sample_date}:")
    top_5 = analyzer.get_top_tickers(sample_date, n=top_results)
    print(top_5.to_string(index=False))

    print("\n" + "=" * 50)
    latest_date = analyzer.date_range[1]
    print(f"\nTop {top_results} tickers by momentum on {latest_date.date()} (latest):")
    top_5_latest = analyzer.get_top_tickers(latest_date, n=top_results)
    print(top_5_latest.to_string(index=False))


if __name__ == "__main__":
    main()
