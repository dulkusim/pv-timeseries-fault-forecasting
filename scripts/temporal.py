import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer


class MinuteIndexer(BaseIndexer):
    def get_window_bounds(
        self, num_values=0, min_periods=None, center=None, closed=None, step=None
    ):
        end = np.arange(1, num_values + 1, dtype=np.int64)
        start = np.maximum(end - self.window_size, self.segment_start)
        return start, end


def minute_rolling(series, window, min_periods):
    idx = series.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or idx.hasnans
        or not idx.is_unique
        or not idx.is_monotonic_increasing
    ):
        raise ValueError("Rolling features require unique ordered timestamps")
    breaks = np.asarray(idx.to_series().diff().ne(pd.Timedelta(minutes=1)))
    starts = np.maximum.accumulate(np.where(breaks, np.arange(len(idx)), 0))
    indexer = MinuteIndexer(window_size=window, segment_start=starts)
    return series.rolling(indexer, min_periods=min_periods)
