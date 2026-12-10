"""이번 주 신호 상품을 1계약씩 보유하고, 장중에 시세와 평가손익을 주기적으로 확인한다.

- 상품마다 진입가에서 일간 변동성(vol_20)의 stop_daily_vol배만큼 불리하게 움직이면 그 상품만 청산한다.
- 실현, 평가손익 합계가 -daily_loss_limit_usd 이하가 되면 모두 청산하고 종료한다.
- end_time에 종료한다. 주간 전략이라 포지션은 다음 리밸런싱까지 보유하고, --close-at-end를 붙이면 모두 청산한다.
- 다시 실행하면 계좌에 있는 같은 방향 포지션을 이어받는다.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

from core.client import create_client
from core.config import DATA_DIR, load_env, load_json
from week08.data import load_feature_data
from week08.orders import DOMESTIC_HOURS, SIDE_NAME, Account, OrderLog, domestic_open, pick_targets, submit

RESULTS_DIR = Path(__file__).with_name("results")


class Holding:
    def __init__(self, target, account, side, entry, stop, usd_per_point):
        self.target = target
        self.account = account
        self.side = side
        self.entry = entry
        self.stop = stop
        self.usd_per_point = usd_per_point
        self.open = True
        self.realized = 0.0
        self.unrealized = 0.0

    @property
    def item(self):
        return {"상품": self.target["root"], "종목코드": self.target["symbol"]}

    def can_trade(self):
        return self.target["market"] != "domestic" or domestic_open()


class LiveTrader:
    def __init__(self, config, signal, roots, log):
        self.config = config
        self.live = config["live"]
        self.signal = signal
        self.roots = roots
        self.log = log
        self.holdings = []
        self.stopped = False

    def prepare(self):
        """잔고를 확인해 같은 방향 포지션은 이어받고, 없으면 1계약 진입한다."""
        df = load_feature_data(DATA_DIR / self.config["data_folder"], self.config)
        vols = df.groupby("ticker")["vol_20"].last()
        items = {item["root"]: item for item in self.config["universe"]}
        clients = {}
        for target in pick_targets(self.signal, self.roots):
            market = target["market"]
            clients.setdefault(market, create_client(market))
            account = Account(market, clients[market], target["symbol"])
            side = 1 if target["weight"] > 0 else -1
            item = {"상품": target["root"], "종목코드": target["symbol"]}

            position = account.broker.get_position()
            if position and position[0] != side:
                self.log.write("WARNING", "감시 제외", **item, 사유=f"신호와 반대 방향 포지션({SIDE_NAME[position[0]]}) 보유")
                continue
            if position:
                entry = position[1]
                self.log.write("INFO", "포지션 이어받음", **item, 방향=SIDE_NAME[side], 평균가=entry)
            elif market == "domestic" and not domestic_open():
                self.log.write("WARNING", "감시 제외", **item, 사유=f"국내 주문 시간({DOMESTIC_HOURS[0]} ~ {DOMESTIC_HOURS[1]}) 아님")
                continue
            else:
                entry = submit(self.log, account, side, "진입", item, attempts=1)
                if entry is None:
                    continue
                self.log.write("INFO", "진입 체결", **item, 방향=SIDE_NAME[side], 체결가=entry)

            stop = entry * (1 - side * self.live["stop_daily_vol"] * vols[target["root"]])
            usd_per_point = items[target["root"]]["point_value"] / (self.config["signal"]["usdkrw"] if market == "domestic" else 1)
            self.holdings.append(Holding(target, account, side, entry, stop, usd_per_point))
            self.log.write("INFO", "감시 시작", **item, 방향=SIDE_NAME[side], 진입가=entry, 손절가=f"{stop:.6g}",
                           일간변동성=f"{vols[target['root']]:.2%}")

    def run(self):
        end_time = self.live["end_time"]
        while datetime.now().strftime("%H:%M") < end_time and any(h.open for h in self.holdings):
            self.check()
            if self.stopped:
                return
            time.sleep(self.live["check_seconds"])

    def check(self):
        for holding in self.holdings:
            if not holding.open:
                continue
            try:
                price = holding.account.last_price()
            except Exception as error:
                self.log.write("WARNING", "시세 조회 실패", **holding.item, 내용=str(error)[:200])
                continue
            if price is None:
                continue
            holding.unrealized = holding.side * (price - holding.entry) * holding.usd_per_point
            if holding.side * (price - holding.stop) <= 0:
                self.log.write("WARNING", "손절 조건", **holding.item, 현재가=price, 손절가=f"{holding.stop:.6g}")
                self.close(holding, "손절")

        total = sum(h.realized + (h.unrealized if h.open else 0) for h in self.holdings)
        fields = {h.target["root"]: f"{h.unrealized:+,.0f}" if h.open else f"청산({h.realized:+,.0f})" for h in self.holdings}
        self.log.write("INFO", "상태", **fields, 합계=f"{total:+,.0f}달러", 보유=f"{sum(h.open for h in self.holdings)}개")

        if total <= -self.live["daily_loss_limit_usd"]:
            self.log.write("WARNING", "손실 한도", 합계=f"{total:+,.0f}달러", 한도=f"-{self.live['daily_loss_limit_usd']:,}달러")
            self.close_all("손실 한도")
            self.stopped = True

    def close(self, holding, reason):
        if not holding.can_trade():
            self.log.write("WARNING", "청산 보류", **holding.item, 사유="국내 주문 시간 아님", 조치="다음 장 시작 후 다시 실행")
            return
        price = submit(self.log, holding.account, -holding.side, reason, holding.item, attempts=3)
        if price is None:
            self.log.write("ERROR", "청산 실패", **holding.item, 조치="HTS에서 수동 청산 필요")
            return
        holding.open = False
        holding.realized = holding.side * (price - holding.entry) * holding.usd_per_point
        holding.unrealized = 0.0
        self.log.write("INFO", f"{reason} 체결", **holding.item, 체결가=price, 손익=f"{holding.realized:+,.0f}달러")

    def close_all(self, reason):
        for holding in self.holdings:
            if holding.open:
                self.close(holding, reason)

    def finish(self, close_at_end):
        if close_at_end and not self.stopped:
            self.close_all("종료 청산")
        for holding in self.holdings:
            position = holding.account.broker.get_position()
            if holding.open != bool(position):
                self.log.write("ERROR", "잔고 불일치", **holding.item, 기록="보유" if holding.open else "청산", 계좌=position or "없음",
                               조치="HTS 확인 필요")
        held = [h.target["root"] for h in self.holdings if h.open]
        realized = sum(h.realized for h in self.holdings)
        unrealized = sum(h.unrealized for h in self.holdings if h.open)
        self.log.write("INFO", "종료 요약", 보유=", ".join(held) or "없음", 실현=f"{realized:+,.0f}달러", 평가=f"{unrealized:+,.0f}달러")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal", default=RESULTS_DIR / "signal_20261207.json")
    parser.add_argument("--roots", nargs="*", help="감시할 상품 (예: KTB3 6C). 없으면 계약 수가 0이 아닌 상품 전부")
    parser.add_argument("--end", help="종료 시각 HH:MM (기본값은 config의 end_time)")
    parser.add_argument("--close-at-end", action="store_true", help="종료할 때 모든 포지션 청산")
    return parser.parse_args()


def main():
    # 주문을 내므로 모의 환경에서만 실행한다.
    if load_env()["NH_ENV"].upper() != "DEMO":
        raise SystemExit("NH_ENV가 demo가 아니라서 실행하지 않습니다.")
    args = get_args()
    config = load_json(Path(__file__).with_name("config.json"))
    if args.end:
        config["live"]["end_time"] = args.end
    signal = load_json(args.signal)

    log = OrderLog(datetime.now().strftime("%Y%m%d_%H%M%S"), prefix="live")
    log.write("INFO", "시작", 신호=f"{signal['date']} {signal['version']}", 종료=config["live"]["end_time"],
              종료청산="예" if args.close_at_end else "아니오")
    trader = LiveTrader(config, signal, args.roots, log)
    try:
        trader.prepare()
        trader.run()
    except KeyboardInterrupt:
        log.write("WARNING", "사용자 중단", 조치="종료 청산" if args.close_at_end else "포지션 유지, 다시 실행하면 이어받음")
    finally:
        trader.finish(args.close_at_end)
        log.close()


if __name__ == "__main__":
    main()
