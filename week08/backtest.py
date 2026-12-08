"""주간 리밸런싱 백테스트. 팩터만, CNN만, CNN과 팩터를 합산한 점수를 같은 조건으로 비교한다.

비교 기간에서 세 버전을 비교해 하나를 선택하고, 확인 기간은 선택한 버전(selected_version)만 실행한다.
CNN 점수는 버전과 상관없이 같으므로 리밸런싱 날마다 한 번만 계산하고, 버전마다 점수와 포지션만 다시 만든다.
"""

import argparse
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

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
    return_index_by_ticker = {ticker: rows.set_index("date")["return_index"] for ticker, rows in df.groupby("ticker")}
    # 미국 휴일처럼 국내 상품만 거래한 날은 리밸런싱 날에서 제외한다
    counts = df.groupby("date")["ticker"].nunique()
    open_days = counts.index[counts >= df["ticker"].nunique() / 2]
    logger.info(f"상품 {df['ticker'].nunique()}개, {df['date'].min().date()} ~ {df['date'].max().date()}, "
                f"월물 교체 표시 {int(df['is_roll'].sum())}건")

    summary, all_weeks, all_holdings = [], [], []
    for period, settings in config["backtest"].items():
        dates = rebalance_dates(open_days, settings)
        logger.info(f"\n[{period}] {dates[0].date()} ~ {dates[-1].date()}, 리밸런싱 {len(dates) - 1}회")
        candidates_by_date = weekly_candidates(df, panel, dates, params)
        names = config["versions"] if period == "compare" else [config["selected_version"]]
        for name in names:
            weeks, holdings = run_version(dates, candidates_by_date, return_index_by_ticker, config["versions"][name], config["portfolio"])
            summary.append({"period": period, **summarize(name, weeks)})
            all_weeks += [{"period": period, "version": name, **week} for week in weeks]
            all_holdings += [{"period": period, "version": name, **row} for row in holdings]
    print_summary(summary)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(RESULTS_DIR / "backtest_summary.csv", index=False)
    pd.DataFrame(all_weeks).to_csv(RESULTS_DIR / "backtest_weekly.csv", index=False)
    pd.DataFrame(all_holdings).to_csv(RESULTS_DIR / "backtest_holdings.csv", index=False)


def rebalance_dates(days, settings):
    days = pd.Series(days)
    days = days[(days >= settings["start_date"]) & (days <= settings["end_date"])]
    return list(days.groupby(days.dt.strftime("%G-%V")).min())


def weekly_candidates(df, panel, dates, params):
    """retrain_months마다 전날까지의 데이터로 재학습하고, 리밸런싱 날마다 점수를 계산한다.

    학습 표본이 부족하면 직전 모델을 사용하고, 모델이 아직 없으면 CNN 점수 없이 팩터 값만 계산한다.
    """
    candidates_by_date, model, trained = {}, None, None
    for date in dates[:-1]:
        month = date.to_period("M")
        if model is None or (month - trained).n >= params["retrain_months"]:
            new_model = train(df, panel, date - pd.Timedelta(days=1), params)
            if new_model is not None:
                model, trained = new_model, month
        candidates_by_date[date] = collect_candidates(df, panel, date, model)
    return candidates_by_date


def run_version(dates, candidates_by_date, return_index_by_ticker, weights, rules):
    """리밸런싱 날 종가로 신호를 만든다. 상품별 다음 거래일 종가에 진입하고, 다음 리밸런싱 뒤 첫 거래일 종가에 청산한다."""
    previous_weights, value, weeks, holdings = {}, 1.0, [], []

    for date, next_date in zip(dates, dates[1:]):
        if date not in candidates_by_date or candidates_by_date[date].empty:
            continue
        port = build_portfolio(combine_scores(candidates_by_date[date], weights), rules)
        target_weights = dict(zip(port["ticker"], port["weight"]))

        holding_returns = {ticker: holding_return(return_index_by_ticker[ticker], date, next_date) for ticker in target_weights}
        if any(r is None for r in holding_returns.values()):
            break
        gross = sum(weight * holding_returns[ticker] for ticker, weight in target_weights.items())
        traded = sum(abs(target_weights.get(ticker, 0) - previous_weights.get(ticker, 0))
                     for ticker in set(previous_weights) | set(target_weights))
        net = gross - traded * rules["cost"]
        value *= 1 + net

        weeks.append({
            "date": date.date(), "gross_return": gross, "net_return": net, "turnover": traded,
            "long_exposure": port.loc[port["side"] > 0, "weight"].sum(),
            "short_exposure": -port.loc[port["side"] < 0, "weight"].sum(),
            "portfolio_value": value, "rule_violations": "; ".join(check_rules(port, rules)),
        })
        holdings += [{"date": date.date(), "ticker": ticker, "target_weight": weight} for ticker, weight in target_weights.items()]
        previous_weights = target_weights
    return weeks, holdings


def holding_return(series, date, next_date):
    """date 다음 거래일 종가부터 next_date 다음 거래일 종가까지의 수익률. 데이터가 끝나면 None."""
    after_signal, after_next = series[series.index > date], series[series.index > next_date]
    if after_signal.empty or after_next.empty:
        return None
    return after_next.iloc[0] / after_signal.iloc[0] - 1


def summarize(name, weeks):
    net = np.array([week["net_return"] for week in weeks])
    values = np.array([1.0] + [week["portfolio_value"] for week in weeks])
    peak = np.maximum.accumulate(values)
    years = len(weeks) / 52
    return {
        "version": name,
        "weeks": len(weeks),
        "total_return": values[-1] - 1,
        "annual_return": values[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "annual_vol": net.std(ddof=1) * math.sqrt(52),
        "sharpe": net.mean() / net.std(ddof=1) * math.sqrt(52),
        "max_drawdown": ((values - peak) / peak).min(),
        "hit_rate": (net > 0).mean(),
        "avg_turnover": np.mean([week["turnover"] for week in weeks]),
        "rule_violation_weeks": sum(bool(week["rule_violations"]) for week in weeks),
    }


def print_summary(rows):
    logger.info("\n기간 | 버전 | 주 | 누적 | 연수익 | 연변동성 | 샤프 | 최대 낙폭 | 승률 | 주간 거래 | 규칙 위반 주")
    for row in rows:
        logger.info(f"{row['period']} | {row['version']} | {row['weeks']} | {row['total_return']:+.1%} | {row['annual_return']:+.1%} | "
                    f"{row['annual_vol']:.1%} | {row['sharpe']:.2f} | {row['max_drawdown']:.1%} | {row['hit_rate']:.0%} | "
                    f"{row['avg_turnover']:.2f} | {row['rule_violation_weeks']}")


if __name__ == "__main__":
    main()
