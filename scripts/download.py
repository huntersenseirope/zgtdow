# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Download the raw data into data/raw/."""

import sys

from options_risk_monitor import config, data


def main():
    # Pass --refresh to download everything again.
    refresh = "--refresh" in sys.argv
    settings = config.load_config()
    start, end = settings["sample"]["start"], settings["sample"]["end"]
    for ticker in settings["tickers"].values():
        data.download_yahoo(ticker, start, end, config.RAW, refresh)
    data.download_fred(settings["fred_series"], config.RAW, refresh)


if __name__ == "__main__":
    main()
