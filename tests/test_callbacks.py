import numpy as np
import pytest

from mlforecast.callbacks import SaveFeatures
from mlforecast.core import TimeSeries
from mlforecast.utils import generate_daily_series


class NaiveModel:
    def predict(self, X):
        return X["lag1"]


def _saved_features(engine, horizon=3):
    series = generate_daily_series(2, equal_ends=True, engine=engine)
    freq = "1d" if engine == "polars" else "D"
    ts = TimeSeries(freq=freq, lags=[1, 2])
    ts.fit_transform(series, id_col="unique_id", time_col="ds", target_col="y")
    cbk = SaveFeatures()
    ts.predict({"naive": NaiveModel()}, horizon, before_predict_callback=cbk)
    return cbk


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_get_features_with_step_keeps_saved_inputs(engine):
    cbk = _saved_features(engine)
    with_step = cbk.get_features(with_step=True)
    assert list(with_step.columns) == ["lag1", "lag2", "step"]
    assert list(cbk.get_features().columns) == ["lag1", "lag2"]
    assert all("step" not in df.columns for df in cbk._inputs)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_get_features_matches_before_and_after_with_step(engine):
    cbk = _saved_features(engine)
    before = cbk.get_features()
    cbk.get_features(with_step=True)
    after = cbk.get_features()
    assert list(after.columns) == list(before.columns)
    np.testing.assert_array_equal(after["lag1"], before["lag1"])
    np.testing.assert_array_equal(after["lag2"], before["lag2"])
