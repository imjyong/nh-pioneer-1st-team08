"""점수 상위는 매수, 하위는 매도하고, 상품마다 변동성에 반비례하게 비중을 정한다."""

import math

import pandas as pd


def build_portfolio(candidates, rules):
    """같은 섹터는 한쪽에 max_per_sector개까지만 담는다. 매수와 매도에 같은 상품이 겹치지 않게 매수부터 선택한다."""
    ranked = candidates.sort_values("score", ascending=False)
    longs = select_with_sector_limit(ranked, rules["long_names"], rules["max_per_sector"], set())
    shorts = select_with_sector_limit(ranked.iloc[::-1], rules["short_names"], rules["max_per_sector"], set(longs["ticker"]))

    port = pd.concat([longs.assign(side=1), shorts.assign(side=-1)], ignore_index=True)
    # 상품마다 연 변동성 risk_per_name(3%)만큼 위험을 지도록 명목 비중을 정하되, max_weight(50%)를 넘지 않게 한다
    annual_vol = port["vol_20"] * math.sqrt(252)
    port["weight"] = port["side"] * (rules["risk_per_name"] / annual_vol).clip(upper=rules["max_weight"])
    return port[["ticker", "sector", "score", "side", "weight"]]


def select_with_sector_limit(ranked, count, per_sector, excluded_tickers):
    chosen, sector_counts = [], {}
    for row in ranked.itertuples():
        if len(chosen) == count:
            break
        if row.ticker in excluded_tickers or sector_counts.get(row.sector, 0) >= per_sector:
            continue
        chosen.append(row.Index)
        sector_counts[row.sector] = sector_counts.get(row.sector, 0) + 1
    return ranked.loc[chosen]


def check_rules(port, rules):
    """주문 전에 규칙 위반을 찾아 문장 목록으로 반환한다. 비어 있으면 통과."""
    problems = []
    for side, name, count in [(1, "매수", rules["long_names"]), (-1, "매도", rules["short_names"])]:
        side_positions = port[port["side"] == side]
        if len(side_positions) < count:
            problems.append(f"{name} {len(side_positions)}개 (목표 {count})")
        crowded = side_positions["sector"].value_counts()
        for sector, n in crowded[crowded > rules["max_per_sector"]].items():
            problems.append(f"{name} {sector} {n}개 (한도 {rules['max_per_sector']})")
    for row in port.itertuples():
        if abs(row.weight) > rules["max_weight"] + 1e-9:
            problems.append(f"{row.ticker} 비중 {row.weight:.0%} (한도 {rules['max_weight']:.0%})")
    if port["ticker"].duplicated().any():
        problems.append("같은 상품이 매수와 매도에 모두 포함됨")
    return problems
