"""Write data/EURJPY_H1_pre2016.csv: public EURJPY H1 (2007-08 .. day before the broker data starts),
converted to broker server time, with the broker's median spread per hour. Used by breakout_bot.py so that the
live filter is trained on the same history as in the research backtest.
Source: github.com/TheSnowGuru/Stocks-Futures-Financial-Time-series-Tick-Bar-Data forex/eurjpy/EURJPY_H1.csv
(download it to rawdata/snowguru/EURJPY_H1.csv first)."""
import sys; sys.path.insert(0, "research")
import common as C
e = C.h1_extended()
pre = e[e.src == "public"].drop(columns="src")
pre.to_csv(C.DATA / "EURJPY_H1_pre2016.csv")
print(len(pre), pre.index[0], pre.index[-1])
