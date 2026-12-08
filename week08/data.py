"""NH API 연결선물 일봉을 조회해 저장하고, 상품별 피처를 만든다."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from core.bars import save_bars
from core.client import create_client
from core.config import DATA_DIR, load_json
from core.market_data import fetch_chart

logger = logging.getLogger(__name__)

FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "hl_spread", "oc_spread", "volume_z",
    "oi_change_5", "ma_gap_5", "ma_gap_20", "rsi_14", "vol_ratio", "ret_60d",
]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).with_name("config.json"))
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_json(get_args().config)
    folder = DATA_DIR / config["data_folder"]
    clients = {}
    for item in config["universe"]:
        market = item["market"]
        clients.setdefault(market, create_client(market))
        bars = fetch_continuous(clients[market], item, config["max_bars"])
        if not bars:
            raise SystemExit(f"{item['root']} 조회 결과가 없습니다. 종목코드({item['symbol']})를 확인하세요.")
        save_bars(bars, folder / f"{item['root']}.csv")
        logger.info(f"{item['root']:4s} {len(bars):5d}일 ({bars[0].date} ~ {bars[-1].date})")


def fetch_continuous(client, item, count):
    if item["market"] == "domestic":
        payload = {"nght_tp": "1", "sym": item["symbol"], "cidx_yn": "1", "fut_cidx_exp_mod": "1"}
        return fetch_chart(client, "/trade/v1/domestic/chart-daily", payload, count)
    payload = {"exch_cd": item["exchange"], "sym": item["symbol"], "cidx_yn": "1"}
    return fetch_chart(client, "/trade/v1/overseas/chart-daily", payload, count)


def load_feature_data(folder, config):
    tables = []
    for item in config["universe"]:
        path = folder / f"{item['root']}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path}가 없습니다. python3 -m week08.data를 먼저 실행하세요.")
        table = pd.read_csv(path, dtype={"date": str})
        table["ticker"] = item["root"]
        table["sector"] = item["sector"]
        table["market"] = item["market"]
        tables.append(table)

    df = pd.concat(tables, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.rename(columns={"cum_volume": "volume"}).drop(columns="time")
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    # 해외 연결선물은 종가가 그날 고가, 저가 범위를 벗어난 날이 포함되어 있어 제외한다 (README 7절)
    df = df[(df["close"] <= df["high"] * 1.0001) & (df["close"] >= df["low"] * 0.9999)]
    df = df[df["date"] >= config["data_start"]]
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    add_features(df, config["roll_gap"])
    return df


def add_features(df, roll_gap):
    ticker_groups = df.groupby("ticker", group_keys=False)
    df["ret_1d"] = ticker_groups["close"].pct_change()
    # 연결선물은 월물 교체일의 가격 차이를 보정하지 않는다 (README 7절).
    # 시가 갭이 직전 60일 갭 표준편차의 std_multiplier배를 넘으면 월물 교체로 판단하고, 그날 수익률을 시가 대비 종가로 대체한다.
    overnight_gap = df["open"] / ticker_groups["close"].shift(1) - 1
    rolling_gap_std = overnight_gap.groupby(df["ticker"]).transform(lambda x: x.rolling(60, min_periods=20).std().shift(1))
    df["is_roll"] = ((overnight_gap.abs() > roll_gap["std_multiplier"] * rolling_gap_std)
                     & (overnight_gap.abs() > roll_gap["min_abs_gap"]))
    df.loc[df["is_roll"], "ret_1d"] = df["close"] / df["open"] - 1

    df["ret_1d"] = df["ret_1d"].fillna(0.0)
    df["return_index"] = (1 + df["ret_1d"]).groupby(df["ticker"]).cumprod()
    ticker_groups = df.groupby("ticker", group_keys=False)

    for days in [5, 20, 60]:
        df[f"ret_{days}d"] = ticker_groups["return_index"].pct_change(days)
    df["hl_spread"] = (df["high"] - df["low"]) / df["close"]
    df["oc_spread"] = df["close"] / df["open"] - 1

    volume_mean = ticker_groups["volume"].transform(lambda x: x.rolling(20, min_periods=10).mean())
    volume_std = ticker_groups["volume"].transform(lambda x: x.rolling(20, min_periods=10).std())
    df["volume_z"] = (df["volume"] - volume_mean) / volume_std.replace(0, np.nan)
    df["oi_change_5"] = ticker_groups["open_interest"].pct_change(5) if "open_interest" in df.columns else 0.0
    df["ma_gap_5"] = df["return_index"] / ticker_groups["return_index"].transform(lambda x: x.rolling(5).mean()) - 1
    df["ma_gap_20"] = df["return_index"] / ticker_groups["return_index"].transform(lambda x: x.rolling(20).mean()) - 1

    change = ticker_groups["return_index"].diff()
    gain = change.clip(lower=0).groupby(df["ticker"]).transform(lambda x: x.rolling(14).mean())
    loss = (-change.clip(upper=0)).groupby(df["ticker"]).transform(lambda x: x.rolling(14).mean())
    df["rsi_14"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50.0)

    vol_20 = ticker_groups["ret_1d"].transform(lambda x: x.rolling(20, min_periods=15).std())
    vol_120 = ticker_groups["ret_1d"].transform(lambda x: x.rolling(120, min_periods=60).std())
    df["vol_20"] = vol_20
    df["vol_ratio"] = vol_20 / vol_120.replace(0, np.nan)

    for column in FEATURES:
        df[column] = df[column].replace([np.inf, -np.inf], np.nan)
        df[column] = df.groupby("ticker")[column].ffill().fillna(0.0)

    df["trade_day_no"] = ticker_groups.cumcount() + 1
    df["is_eligible"] = (df["trade_day_no"] >= 60) & df["vol_20"].gt(0)


if __name__ == "__main__":
    main()
