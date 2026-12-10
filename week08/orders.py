"""이번 주 신호의 방향대로 모의계좌에 1계약씩 진입하고, 체결을 확인한 뒤 바로 청산한다.

기본 실행은 잔고, 미체결, 보유 포지션 조회만 한다. 주문은 --order를 붙였을 때만 낸다.
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from core.broker import NHBroker
from core.client import create_client
from core.config import load_env, load_json
from core.market_data import fetch_best_quote
from week03.broker import FILLED, MARKET, REJECTED, OverseasBroker

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).with_name("results")
SIDE_NAME = {1: "매수", -1: "매도"}
DOMESTIC_HOURS = ("08:45", "15:35")  # 3년 국채 정규장 08:45 ~ 15:45, 장 마감 직전은 피한다
FILL_TIMEOUT = 15


class OrderLog:
    def __init__(self, run_id, prefix="orders"):
        RESULTS_DIR.mkdir(exist_ok=True)
        formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
        for handler in [logging.StreamHandler(), logging.FileHandler(RESULTS_DIR / f"{prefix}_{run_id}.log", encoding="utf-8")]:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        self.jsonl = open(RESULTS_DIR / f"{prefix}_{run_id}.jsonl", "a", encoding="utf-8")

    def write(self, level, event, **fields):
        logger.log(getattr(logging, level), f"[{event}] " + " | ".join(f"{k}={v}" for k, v in fields.items()))
        record = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), "level": level,
                  "event": event, "data": fields}
        self.jsonl.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self.jsonl.flush()

    def close(self):
        self.jsonl.close()


class Account:
    """국내, 해외 브로커의 주문 방식 차이를 맞춘다."""

    def __init__(self, market, client, symbol):
        self.market = market
        self.client = client
        self.symbol = symbol
        self.broker = NHBroker(client, symbol) if market == "domestic" else OverseasBroker(client, symbol)

    def place_market(self, side):
        """해외는 시장가. 국내는 3년 국채선물 3월물 시장가가 5039로 거부되어 최우선 반대 호가 지정가로 낸다 (README 7절)."""
        if self.market == "domestic":
            quote = fetch_best_quote(self.client, self.symbol)
            if quote is None:
                raise RuntimeError("국내 호가 조회 결과 없음")
            ask, bid = quote
            return self.broker.place_order(side, ask if side == 1 else bid)
        return self.broker.place_order(side, MARKET)

    def last_price(self):
        """국내는 최우선 호가 중간값, 해외는 최근 1분봉 종가. 조회되지 않으면 None."""
        if self.market == "domestic":
            quote = fetch_best_quote(self.client, self.symbol)
            return (quote[0] + quote[1]) / 2 if quote else None
        payload = {"exch_cd": "FCME", "sym": self.symbol, "dcnt": "1", "req_qty": "1", "nxt_key": "99999999"}
        rows = self.client.post("/trade/v1/overseas/chart-minute", payload).get("Occurs1") or []
        row = rows if isinstance(rows, dict) else (rows[0] if rows else None)
        return float(row["occurs1_close_pric"]) if row else None

    def wait_fill(self, order_no):
        """체결가를 반환한다. 거부되거나 시간 안에 체결이 없으면 (None, 사유)."""
        deadline = time.time() + FILL_TIMEOUT
        order = None
        while time.time() < deadline:
            order = self.broker.get_order(order_no)
            if order and self._filled(order):
                return order["price"], ""
            if order and self._rejected(order):
                return None, order["reason"] or "거부"
            time.sleep(0.5)
        return None, "시간 초과" if order else "주문내역 없음"

    def cancel(self, order_no, side):
        """국내 지정가가 남았을 때 취소하고, 취소 직전에 체결됐으면 체결가를 반환한다."""
        self.broker.cancel_order(order_no, side)
        time.sleep(1)
        order = self.broker.get_order(order_no)
        return order["price"] if order and self._filled(order) else None

    def _filled(self, order):
        if self.market == "domestic":
            return order["filled"] >= 1 and order["remaining"] == 0
        return order["status"] == FILLED

    def _rejected(self, order):
        return order["rejected"] if self.market == "domestic" else order["status"] == REJECTED


def domestic_open():
    now = datetime.now()
    return now.weekday() < 5 and DOMESTIC_HOURS[0] <= now.strftime("%H:%M") <= DOMESTIC_HOURS[1]


def pick_targets(signal, roots):
    targets = [t for t in signal["targets"] if t["contracts"] != 0]
    if roots:
        targets = [t for t in signal["targets"] if t["root"] in roots]
    return targets


def check_account(log, accounts):
    """주문 전 계좌 상태. 같은 상품에 이미 포지션이나 미체결이 있으면 그 상품은 주문하지 않는다."""
    ready = []
    for target, account in accounts:
        position = account.broker.get_position()
        open_orders = account.broker.count_open_orders()
        log.write("INFO", "주문 전 확인", 상품=target["root"], 종목코드=target["symbol"],
                  방향=SIDE_NAME[1 if target["weight"] > 0 else -1],
                  포지션=f"{SIDE_NAME[position[0]]} {position[1]}" if position else "없음", 미체결=f"{open_orders}건")
        if position or open_orders:
            log.write("WARNING", "주문 제외", 상품=target["root"], 사유="기존 포지션 또는 미체결 있음")
        else:
            ready.append((target, account))
    return ready


def submit(log, account, side, purpose, item, attempts):
    """주문하고 체결가를 반환한다. 국내 지정가가 시간 안에 체결되지 않으면 취소하고 새 호가로 다시 낸다."""
    for attempt in range(1, attempts + 1):
        order_no = account.place_market(side)
        log.write("INFO", f"{purpose} 주문", **item, 방향=SIDE_NAME[side], 주문번호=order_no, 시도=attempt)
        price, reason = account.wait_fill(order_no)
        if price is None and account.market == "domestic" and reason == "시간 초과":
            price = account.cancel(order_no, side)
            log.write("WARNING", "미체결 취소", **item, 주문번호=order_no, 취소전체결="있음" if price else "없음")
        if price is not None:
            return price
        log.write("ERROR", f"{purpose} 실패", **item, 주문번호=order_no, 사유=reason)
        if account.market != "domestic":
            break
    return None


def round_trip(log, target, account):
    side = 1 if target["weight"] > 0 else -1
    item = {"상품": target["root"], "종목코드": target["symbol"]}

    entry = submit(log, account, side, "진입", item, attempts=1)
    if entry is None:
        return None
    position = account.broker.get_position()
    log.write("INFO", "진입 체결", **item, 체결가=entry, 잔고=f"{SIDE_NAME[position[0]]} {position[1]}" if position else "조회 안 됨")

    exit_price = submit(log, account, -side, "청산", item, attempts=3)
    if exit_price is None:
        log.write("ERROR", "청산 실패", **item, 조치="HTS에서 수동 청산 필요")
        return None
    pnl = side * (exit_price - entry) * target["point_value"]
    unit = "원" if target["market"] == "domestic" else "달러"
    log.write("INFO", "청산 체결", **item, 체결가=exit_price, 손익=f"{pnl:+,.0f}{unit}")
    return {"root": target["root"], "side": SIDE_NAME[side], "entry": entry, "exit": exit_price}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal", default=RESULTS_DIR / "signal_20261207.json")
    parser.add_argument("--roots", nargs="*", help="주문할 상품 (예: KTB3 6C). 없으면 계약 수가 0이 아닌 상품 전부")
    parser.add_argument("--order", action="store_true", help="실제로 모의 주문을 낸다")
    return parser.parse_args()


def main():
    # 주문을 내므로 모의 환경에서만 실행한다.
    if load_env()["NH_ENV"].upper() != "DEMO":
        raise SystemExit("NH_ENV가 demo가 아니라서 실행하지 않습니다.")
    args = get_args()
    config = load_json(Path(__file__).with_name("config.json"))
    point_values = {item["root"]: item["point_value"] for item in config["universe"]}
    signal = load_json(args.signal)

    log = OrderLog(datetime.now().strftime("%Y%m%d_%H%M%S"))
    log.write("INFO", "시작", 신호=f"{signal['date']} {signal['version']}", 모드="주문" if args.order else "조회만")

    clients = {}
    accounts = []
    for target in pick_targets(signal, args.roots):
        target = {**target, "point_value": point_values[target["root"]]}
        if target["market"] == "domestic" and args.order and not domestic_open():
            log.write("WARNING", "주문 제외", 상품=target["root"], 사유=f"국내 주문 시간({DOMESTIC_HOURS[0]} ~ {DOMESTIC_HOURS[1]}) 아님")
            continue
        if target["market"] not in clients:
            clients[target["market"]] = create_client(target["market"])
        accounts.append((target, Account(target["market"], clients[target["market"]], target["symbol"])))

    try:
        ready = check_account(log, accounts)
        for market, client in clients.items():
            broker = NHBroker(client, "") if market == "domestic" else OverseasBroker(client, "")
            unit = "원" if market == "domestic" else "달러"
            log.write("INFO", "예탁자산", 구분="국내" if market == "domestic" else "해외", 금액=f"{broker.get_deposit():,.0f}{unit}")
        if not args.order:
            return

        results = []
        for target, account in ready:
            try:
                result = round_trip(log, target, account)
            except Exception as error:
                log.write("ERROR", "오류", 상품=target["root"], 내용=str(error)[:300])
                result = None
            if result:
                results.append(result)
            time.sleep(1)

        for target, account in accounts:
            position, open_orders = account.broker.get_position(), account.broker.count_open_orders()
            if position or open_orders:
                log.write("ERROR", "최종 확인", 상품=target["root"], 포지션=position, 미체결=f"{open_orders}건", 조치="수동 확인 필요")
        log.write("INFO", "종료 요약", 성공=f"{len(results)} / {len(ready)}개",
                  **{r["root"]: f"{r['side']} 진입 {r['entry']}, 청산 {r['exit']}" for r in results})
    finally:
        log.close()


if __name__ == "__main__":
    main()
