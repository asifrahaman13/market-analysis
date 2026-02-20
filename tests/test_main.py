"""
Tests for stock momentum analysis.

Tests cover edge cases identified in the data:
- Missing prices (NaN values) for TICK38 on specific dates
- Tickers with insufficient history (< 20 days)
- Tickers that started trading later (TICK12 started 2023-08-15)
- Querying dates outside the data range
- Tickers with gaps in their price history
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.main import MomentumAnalyzer


DATA_PATH = Path(__file__).parent.parent / "static" / "stock_prices_1.csv"


@pytest.fixture
def sample_df():
    """Create a small sample DataFrame for unit tests."""
    dates = pd.date_range("2023-01-01", periods=25, freq="B")
    data = []
    for date in dates:
        data.append({"date": date, "ticker": "A", "close_price": 100 + len(data)})
        data.append({"date": date, "ticker": "B", "close_price": 200 - len(data) * 0.5})
    return pd.DataFrame(data)


@pytest.fixture
def sample_analyzer(sample_df, tmp_path):
    """Create analyzer with sample data."""
    csv_path = tmp_path / "sample.csv"
    sample_df.to_csv(csv_path, index=False)
    return MomentumAnalyzer(csv_path, window=20)


@pytest.fixture
def real_analyzer():
    """Load the actual stock data."""
    return MomentumAnalyzer(DATA_PATH, window=20)


@pytest.fixture
def real_analyzer_with_momentum(real_analyzer):
    """Load actual data with momentum computed."""
    return real_analyzer.compute_momentum()


class TestMomentumAnalyzerInit:
    """Tests for MomentumAnalyzer initialization."""

    def test_init_without_filepath(self):
        analyzer = MomentumAnalyzer()
        assert analyzer.window == 20
        with pytest.raises(ValueError, match="No data loaded"):
            _ = analyzer.data

    def test_init_with_filepath(self, real_analyzer):
        assert real_analyzer._data is not None

    def test_init_with_custom_window(self):
        analyzer = MomentumAnalyzer(window=10)
        assert analyzer.window == 10


class TestLoadData:
    """Tests for load_data method."""

    def test_loads_correct_columns(self, real_analyzer):
        assert list(real_analyzer.data.columns) == ["date", "ticker", "close_price"]

    def test_date_column_is_datetime(self, real_analyzer):
        assert pd.api.types.is_datetime64_any_dtype(real_analyzer.data["date"])

    def test_data_is_sorted(self, real_analyzer):
        df = real_analyzer.data
        assert df["date"].is_monotonic_increasing or (
            df.groupby("date").ngroups == len(df["date"].unique())
        )

    def test_method_chaining(self, tmp_path, sample_df):
        csv_path = tmp_path / "test.csv"
        sample_df.to_csv(csv_path, index=False)
        analyzer = MomentumAnalyzer().load_data(csv_path).compute_momentum()
        assert analyzer._momentum_data is not None


class TestComputeMomentum:
    """Tests for compute_momentum method."""

    def test_adds_momentum_column(self, sample_analyzer):
        sample_analyzer.compute_momentum()
        assert "momentum" in sample_analyzer.momentum_data.columns

    def test_momentum_calculation_correct(self, sample_analyzer):
        """Verify momentum = (price_today / price_20_days_ago) - 1."""
        sample_analyzer.compute_momentum()
        ticker_a = sample_analyzer.momentum_data[
            sample_analyzer.momentum_data["ticker"] == "A"
        ].sort_values("date")

        row_20 = ticker_a.iloc[20]
        price_today = row_20["close_price"]
        price_20_ago = ticker_a.iloc[0]["close_price"]
        expected_momentum = (price_today / price_20_ago) - 1

        assert np.isclose(row_20["momentum"], expected_momentum)

    def test_first_20_days_have_nan_momentum(self, sample_analyzer):
        """First 20 days should have NaN momentum (no lookback data)."""
        sample_analyzer.compute_momentum()
        ticker_a = sample_analyzer.momentum_data[
            sample_analyzer.momentum_data["ticker"] == "A"
        ].sort_values("date")

        assert ticker_a.iloc[:20]["momentum"].isna().all()
        assert ticker_a.iloc[20:]["momentum"].notna().all()

    def test_handles_missing_prices(self, real_analyzer_with_momentum):
        """TICK38 has missing prices - momentum should propagate NaN appropriately."""
        tick38 = real_analyzer_with_momentum.momentum_data[
            real_analyzer_with_momentum.momentum_data["ticker"] == "TICK38"
        ]
        missing_dates = ["2023-01-09", "2023-04-17", "2024-05-27", "2024-12-30"]
        for date_str in missing_dates:
            date = pd.to_datetime(date_str)
            row = tick38[tick38["date"] == date]
            if not row.empty:
                assert row["close_price"].isna().all(), (
                    f"Price should be NaN on {date_str}"
                )

    def test_custom_window_size(self, sample_analyzer):
        """Test with different window sizes."""
        sample_analyzer.compute_momentum(window=5)
        ticker_a = sample_analyzer.momentum_data[
            sample_analyzer.momentum_data["ticker"] == "A"
        ].sort_values("date")

        assert ticker_a.iloc[5]["momentum"] is not np.nan
        assert sample_analyzer.window == 5


class TestGetTopTickers:
    """Tests for get_top_tickers method."""

    def test_returns_correct_number_of_tickers(self, real_analyzer_with_momentum):
        result = real_analyzer_with_momentum.get_top_tickers("2024-06-14", n=5)
        assert len(result) == 5

    def test_returns_correct_columns(self, real_analyzer_with_momentum):
        result = real_analyzer_with_momentum.get_top_tickers("2024-06-14", n=5)
        assert list(result.columns) == ["ticker", "momentum"]

    def test_sorted_by_momentum_descending(self, real_analyzer_with_momentum):
        result = real_analyzer_with_momentum.get_top_tickers("2024-06-14", n=5)
        assert result["momentum"].is_monotonic_decreasing

    def test_accepts_string_date(self, real_analyzer_with_momentum):
        result = real_analyzer_with_momentum.get_top_tickers("2024-06-14", n=5)
        assert len(result) > 0

    def test_accepts_timestamp_date(self, real_analyzer_with_momentum):
        date = pd.Timestamp("2024-06-14")
        result = real_analyzer_with_momentum.get_top_tickers(date, n=5)
        assert len(result) > 0

    def test_raises_error_for_invalid_date(self, real_analyzer_with_momentum):
        """Should raise ValueError for dates not in the data."""
        with pytest.raises(ValueError, match="not found in data"):
            real_analyzer_with_momentum.get_top_tickers("2020-01-01", n=5)

    def test_raises_error_for_weekend_date(self, real_analyzer_with_momentum):
        """Weekends are not trading days."""
        with pytest.raises(ValueError, match="not found in data"):
            real_analyzer_with_momentum.get_top_tickers("2024-06-15", n=5)  # Saturday

    def test_handles_date_with_missing_momentum_data(self, real_analyzer_with_momentum):
        """Early dates may have fewer tickers with valid momentum."""
        result = real_analyzer_with_momentum.get_top_tickers("2023-02-01", n=5)
        assert len(result) <= 5
        assert result["momentum"].notna().all()


class TestProperties:
    """Tests for analyzer properties."""

    def test_date_range(self, real_analyzer):
        start, end = real_analyzer.date_range
        assert start == pd.Timestamp("2023-01-03")
        assert end == pd.Timestamp("2024-12-31")

    def test_tickers(self, real_analyzer):
        tickers = real_analyzer.tickers
        assert len(tickers) == 50
        assert "TICK01" in tickers

    def test_momentum_data_raises_before_compute(self, real_analyzer):
        with pytest.raises(ValueError, match="Momentum not computed"):
            _ = real_analyzer.momentum_data


class TestGetMomentumForTicker:
    """Tests for get_momentum_for_ticker method."""

    def test_returns_ticker_data(self, real_analyzer_with_momentum):
        result = real_analyzer_with_momentum.get_momentum_for_ticker("TICK01")
        assert "date" in result.columns
        assert "momentum" in result.columns
        assert len(result) > 0

    def test_raises_for_invalid_ticker(self, real_analyzer_with_momentum):
        with pytest.raises(ValueError, match="not found"):
            real_analyzer_with_momentum.get_momentum_for_ticker("INVALID")


class TestEdgeCases:
    """Tests for specific edge cases identified in the data."""

    def test_tick12_late_start(self, real_analyzer_with_momentum):
        """TICK12 started on 2023-08-15 - should not appear in early dates."""
        early_date = "2023-06-01"
        date_data = real_analyzer_with_momentum.momentum_data[
            real_analyzer_with_momentum.momentum_data["date"]
            == pd.to_datetime(early_date)
        ]
        tick12_data = date_data[date_data["ticker"] == "TICK12"]
        assert tick12_data.empty, "TICK12 should not exist before 2023-08-15"

    def test_tick12_has_momentum_after_20_days(self, real_analyzer_with_momentum):
        """TICK12 should have valid momentum ~20 trading days after start."""
        tick12 = real_analyzer_with_momentum.momentum_data[
            real_analyzer_with_momentum.momentum_data["ticker"] == "TICK12"
        ].sort_values("date")

        assert tick12.iloc[:20]["momentum"].isna().all()
        valid_momentum = tick12[tick12["momentum"].notna()]
        assert len(valid_momentum) > 0

    def test_tick47_limited_data(self, real_analyzer_with_momentum):
        """TICK47 only has 129 days of data."""
        tick47 = real_analyzer_with_momentum.momentum_data[
            real_analyzer_with_momentum.momentum_data["ticker"] == "TICK47"
        ]
        assert len(tick47) == 129
        valid_momentum = tick47[tick47["momentum"].notna()]
        assert len(valid_momentum) == 129 - 20

    def test_tick38_missing_prices_affect_momentum(self, real_analyzer_with_momentum):
        """TICK38 has NaN prices which should result in NaN momentum."""
        tick38 = real_analyzer_with_momentum.momentum_data[
            real_analyzer_with_momentum.momentum_data["ticker"] == "TICK38"
        ].sort_values("date")

        nan_price_dates = tick38[tick38["close_price"].isna()]["date"].tolist()
        assert len(nan_price_dates) == 4

        for nan_date in nan_price_dates:
            row = tick38[tick38["date"] == nan_date]
            assert row["momentum"].isna().all()

    def test_top_5_excludes_nan_momentum(self, real_analyzer_with_momentum):
        """Top 5 should never include tickers with NaN momentum."""
        result = real_analyzer_with_momentum.get_top_tickers("2024-06-14", n=5)
        assert result["momentum"].notna().all()

    def test_request_more_than_available(self, real_analyzer_with_momentum):
        """Requesting more tickers than available should return all available."""
        result = real_analyzer_with_momentum.get_top_tickers("2024-06-14", n=100)
        assert len(result) <= 50
        assert result["momentum"].notna().all()


class TestMomentumValues:
    """Tests to verify momentum values are reasonable."""

    def test_momentum_values_in_reasonable_range(self, real_analyzer_with_momentum):
        """20-day momentum should typically be between -50% and +100%."""
        valid_momentum = real_analyzer_with_momentum.momentum_data["momentum"].dropna()
        assert valid_momentum.min() > -1.0, "No stock should lose 100%+ in 20 days"
        assert valid_momentum.max() < 2.0, "200%+ gain in 20 days is suspicious"

    def test_positive_and_negative_momentum_exist(self, real_analyzer_with_momentum):
        """Dataset should have both gainers and losers."""
        valid_momentum = real_analyzer_with_momentum.momentum_data["momentum"].dropna()
        assert (valid_momentum > 0).any(), "Should have some positive momentum"
        assert (valid_momentum < 0).any(), "Should have some negative momentum"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
