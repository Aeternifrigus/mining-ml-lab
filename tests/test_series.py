import numpy as np
from minerl import MineParams, synthetic_mine, make_scenario
from minerl.series import load_price_series, load_rain_series

P = MineParams(T=20)


def test_real_series_loaders_feed_the_scenario(tmp_path):
    pd = __import__("pandas")
    pd.DataFrame({"period": [f"2020M{m:02d}" for m in range(1, 13)],
                  "price": np.linspace(5000, 6000, 12)}).to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"date": range(200), "rain_mm": np.tile([0, 0, 30, 5], 50)}).to_csv(tmp_path / "r.csv", index=False)
    price, rain = load_price_series(tmp_path / "p.csv"), load_rain_series(tmp_path / "r.csv")
    s = make_scenario(synthetic_mine(0, P), P, 1, price_series=price, rain_series=rain)
    assert s.price[0] == 1.0 and len(s.price) == P.T
    assert s.rain_factor.min() < 1.0
