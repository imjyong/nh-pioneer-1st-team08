"""가장 최근 일봉으로 이번 주 목표 포지션을 계산하고, 상품별 계약 수로 변환한다.

계산과 기록만 하고 주문은 내지 않는다. 일봉을 새로 조회하려면 먼저 python3 -m week08.data를 실행한다.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from core.config import DATA_DIR, load_json
from week08.data import load_feature_data
from week08.model import FeaturePanel, add_labels, collect_candidates, combine_scores, train
from week08.portfolio import build_portfolio, check_rules

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).with_name("results")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).with_name("config.json"))
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_json(get_args().config)
    params = config["model"]
    np.random.seed(params["seed"])

    df = load_feature_data(DATA_DIR / config["data_folder"], config)
    add_labels(df, params["horizon"])
    panel = FeaturePanel(df, params["lookback"])
    date = df["date"].max()

    weights = config["versions"][config["selected_version"]]
    model = train(df, panel, date, params) if weights["cnn"] > 0 else None
    if weights["cnn"] > 0 and model is None:
        raise SystemExit("학습 표본이 부족합니다.")
    scores = combine_scores(collect_candidates(df, panel, date, model), weights)
    port = build_portfolio(scores, config["portfolio"])
    problems = check_rules(port, config["portfolio"])

    items = {item["root"]: item for item in config["universe"]}
    closes = df[df["date"] <= date].groupby("ticker")["close"].last()
    targets = []
    for row in port.itertuples():
        item = items[row.ticker]
        capital = config["signal"]["capital_usd"] * (config["signal"]["usdkrw"] if item["market"] == "domestic" else 1)
        notional = closes[row.ticker] * item["point_value"]
        contracts = int(round(row.weight * capital / notional))
        targets.append({"root": row.ticker, "symbol": item["symbol"], "market": item["market"], "sector": row.sector,
                       "score": round(row.score, 3), "weight": round(row.weight, 3), "contracts": contracts})

    logger.info(f"[신호] {date.date()} 종가 기준, 버전 {config['selected_version']}")
    for target in sorted(targets, key=lambda item: -item["weight"]):
        side = "매수" if target["weight"] > 0 else "매도"
        logger.info(f"  {side} {target['root']:4s} {target['symbol']:9s} {target['sector']:4s} 점수 {target['score']:.3f} "
                    f"비중 {target['weight']:+.0%}, {target['contracts']:+d}계약")
    logger.info("규칙 점검: " + ("; ".join(problems) if problems else "통과"))

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"signal_{date:%Y%m%d}.json"
    path.write_text(json.dumps({"date": str(date.date()), "version": config["selected_version"],
                                "problems": problems, "targets": targets}, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"저장: {path.name}")


if __name__ == "__main__":
    main()
