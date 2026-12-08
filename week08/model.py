"""가격 흐름을 GASF 이미지로 변환하고, CNN으로 상품을 점수화한다.

학습 때 5일 뒤 수익률 상위 25%와 하위 25%만 남기고 중간은 제외하므로, 출력은 "상위 25%에 들 확률"이 아니라
"상위 꼬리와 하위 꼬리 중 상위 쪽일 점수"다.
"""

import copy
import logging

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from week08.data import FEATURES

logger = logging.getLogger(__name__)
# MPS는 같은 시드로도 결과가 달라져 CPU로 고정한다 (README 7절)
DEVICE = torch.device("cpu")
torch.use_deterministic_algorithms(True)


class GAFClassifier(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Linear(48, 24), nn.GELU(), nn.Dropout(0.15), nn.Linear(24, 1))

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def gasf(window):
    """(일수, 피처) 창을 피처마다 (일수 × 일수) GASF 이미지로 변환한다.

    피처별로 5 ~ 95% 구간에서 잘라 [-1, 1]로 정규화하므로 움직임의 절대 크기는 이미지에 직접 남지 않는다 (README 8절).
    """
    x = np.asarray(window, dtype=np.float32)
    x = np.clip(x, np.nanpercentile(x, 5, axis=0), np.nanpercentile(x, 95, axis=0))
    low = np.nanmin(x, axis=0)
    span = np.nanmax(x, axis=0) - low
    span[span == 0] = 1.0
    x = np.nan_to_num((x - low) / span, nan=0.5)
    phi = np.arccos(np.clip(2 * x - 1, -1, 1)).T
    return np.cos(phi[:, :, None] + phi[:, None, :]).astype(np.float32)


class FeaturePanel:
    """상품별 피처 배열을 보관하고, 날짜를 받으면 그날까지의 창을 반환한다."""

    def __init__(self, df, lookback):
        self.lookback = lookback
        self.data = {}
        for ticker, rows in df.groupby("ticker"):
            self.data[ticker] = (rows["date"].values, rows[FEATURES].values.astype(np.float32))

    def window(self, ticker, date):
        dates, values = self.data[ticker]
        end = np.searchsorted(dates, np.datetime64(date), side="right")
        if end < self.lookback:
            return None
        return values[end - self.lookback:end]


def add_labels(df, horizon):
    ticker_groups = df.groupby("ticker")
    df["fwd_ret"] = ticker_groups["return_index"].shift(-horizon) / df["return_index"] - 1
    df["label_date"] = ticker_groups["date"].shift(-horizon)


def build_samples(df, panel, train_end, params):
    """학습 끝 날짜까지 미래 수익률이 확정된 표본만 사용하고, 학습 라벨이 검증 시작일 전에 끝나도록 나눈다.

    학습과 검증 사이에는 purge_days만큼 제외한다.
    """
    usable = df[(df["label_date"] <= train_end) & df["is_eligible"] & df["fwd_ret"].notna()]
    dates = np.sort(usable["date"].unique())
    if len(dates) < params["train_days"] + params["val_days"] + params["purge_days"]:
        return None
    dates = dates[-(params["train_days"] + params["val_days"] + params["purge_days"]):]
    train_cut, val_start = dates[-(params["val_days"] + params["purge_days"])], dates[-params["val_days"]]

    samples_by_split = {"train": ([], []), "val": ([], [])}
    for date, cross_section in usable[usable["date"].isin(dates)].groupby("date"):
        if len(cross_section) < params["min_names"]:
            continue
        upper = cross_section["fwd_ret"].quantile(params["label_upper_q"])
        lower = cross_section["fwd_ret"].quantile(params["label_lower_q"])
        returns = cross_section["fwd_ret"]
        tail_samples = cross_section[((returns >= upper) | (returns <= lower)) & (returns.abs() >= params["min_label_edge"])]
        if date < train_cut:
            split = "train"
            tail_samples = tail_samples[tail_samples["label_date"] < val_start]
        elif date >= val_start:
            split = "val"
        else:
            continue
        for ticker, ret in zip(tail_samples["ticker"], tail_samples["fwd_ret"]):
            window = panel.window(ticker, date)
            if window is not None:
                samples_by_split[split][0].append(gasf(window))
                samples_by_split[split][1].append(float(ret >= upper))
    return samples_by_split


def train(df, panel, train_end, params):
    samples = build_samples(df, panel, train_end, params)
    if samples is None or len(samples["train"][1]) < 500 or len(samples["val"][1]) < 120:
        logger.info(f"[학습] {train_end.date()} 학습 표본 부족, 이전 모델 유지")
        return None

    torch.manual_seed(params["seed"])
    generator = torch.Generator().manual_seed(params["seed"])
    x_train, y_train = torch.tensor(np.stack(samples["train"][0])), torch.tensor(samples["train"][1]).unsqueeze(1)
    x_val, y_val = torch.tensor(np.stack(samples["val"][0])), torch.tensor(samples["val"][1]).unsqueeze(1)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=params["batch_size"], shuffle=True,
                              generator=generator)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=params["batch_size"])

    model = GAFClassifier(len(FEATURES)).to(DEVICE)
    positives = max(float(y_train.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([max(len(y_train) - positives, 1.0) / positives], device=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])

    best_loss, best_state, wait = float("inf"), None, 0
    for _ in range(params["max_epochs"]):
        model.train()
        for images, targets in train_loader:
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            images = (images + 0.01 * torch.randn_like(images)).clamp(-1, 1)
            optimizer.zero_grad()
            loss = loss_fn(model(images), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = np.mean([loss_fn(model(i.to(DEVICE)), t.to(DEVICE)).item() for i, t in val_loader])
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= params["early_stopping"]:
                break

    model.load_state_dict(best_state)
    logger.info(f"[학습] {train_end.date()} 표본 {len(y_train)} / {len(y_val)}, 검증 손실 {best_loss:.4f}")
    return model


def collect_candidates(df, panel, date, model):
    """그날 거래 가능한 상품마다 CNN 점수, 팩터 값, 변동성을 모은다. 버전별 점수는 combine_scores에서 만든다.

    모델이 아직 없으면 CNN 점수는 0.5로 설정해, CNN을 사용하지 않는 버전은 그대로 계산되게 한다.
    """
    eligible = df[(df["date"] == date) & df["is_eligible"]]
    rows, images = [], []
    for row in eligible.itertuples():
        window = panel.window(row.ticker, date)
        if window is not None:
            images.append(gasf(window))
            rows.append(row)
    if not rows:
        return pd.DataFrame()

    if model is None:
        cnn_scores = np.full(len(rows), 0.5)
    else:
        model.eval()
        with torch.no_grad():
            cnn_scores = torch.sigmoid(model(torch.tensor(np.stack(images)).to(DEVICE))).squeeze(1).cpu().numpy()

    return pd.DataFrame({
        "ticker": [r.ticker for r in rows], "sector": [r.sector for r in rows], "vol_20": [r.vol_20 for r in rows],
        "cnn_score": cnn_scores, "ret_5d": [r.ret_5d for r in rows], "ret_60d": [r.ret_60d for r in rows],
        "rsi_14": [r.rsi_14 for r in rows], "volume_z": [r.volume_z for r in rows],
    })


def combine_scores(candidates, weights):
    """CNN 점수 순위와 다른 팩터를 합산해 상품 점수(0 ~ 1)를 만든다."""
    scored = candidates.copy()
    scored["score"] = (
        weights["cnn"] * scored["cnn_score"].rank(pct=True)
        + weights["momentum"] * scale(scored["ret_60d"])
        + weights["reversal"] * scale(-scored["ret_5d"])
        + weights["rsi"] * scale(-(scored["rsi_14"] - 50).abs())
        + weights["volume"] * scale(scored["volume_z"])
    ).clip(0, 1)
    return scored


def scale(values):
    low, high = np.nanpercentile(values, 5), np.nanpercentile(values, 95)
    if high - low < 1e-12:
        return pd.Series(0.5, index=values.index)
    return ((values.clip(low, high) - low) / (high - low)).fillna(0.5)
