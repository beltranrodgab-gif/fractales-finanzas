"""Build the price caches System D reads (data_cache/market_<today>.pkl and data_cache/fund2_*.pkl) by running only
the data part of fund_engine.py (market data + US universe + per-stock download), nothing after it.

  python tools/build_price_cache.py
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
src = (root / "fund_engine.py").read_text()
marker = "# %% System A and C1 sleeves"
assert marker in src, "fund_engine.py layout changed"
exec(compile(src.split(marker)[0], "fund_engine.py (data part)", "exec"), {"__name__": "fund_engine_data"})
