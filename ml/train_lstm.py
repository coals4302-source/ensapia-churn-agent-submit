"""LSTM(PyTorch) 주차별 조기 예측.

- 입력: 주차별 로그 8주. t주차의 출력은 1~t주차만 보고 "8주차 이후 14일 이탈"을 예측한다.
- 5-fold 교차검증(분류 모델과 같은 폴드), 학습 폴드 안의 15%로 조기 종료.
- 주차별 성능 곡선: LSTM / 같은 기간만 쓴 LightGBM / 접속일만 보는 기준.

실행: python -m ml.train_lstm
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from churn_agent.config import FLAG_THRESHOLD, N_WEEKS, SEED
from ml.common import campaign_onehot, folds, recall_at_share, save_csv, save_json
from ml.features import SEQUENCE_COLUMNS, build_features, load, sequences
from ml.train_classifier import baseline_predict, oof_predict

LOG_COLUMNS = {"tenure_days", "gacha_count", "happy_earned", "happy_spent", "spend_krw", "friend_visits", "flea_uses",
               "idle_days", "notice_popups", "event_gacha_count", "mission_days", "maintenance_hours", "inquiry_wait_days"}


def transform(seq):
    seq = seq.copy()
    for j, name in enumerate(SEQUENCE_COLUMNS):
        if name in LOG_COLUMNS:
            seq[:, :, j] = np.log1p(np.clip(seq[:, :, j], 0, None))
        elif name == "spend_change_krw":
            seq[:, :, j] = np.sign(seq[:, :, j]) * np.log1p(np.abs(seq[:, :, j]))
    return seq


class WeeklyLSTM(nn.Module):
    def __init__(self, n_features, n_campaign, hidden=24):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Sequential(nn.Linear(hidden + n_campaign, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, campaign):
        h, _ = self.lstm(x)
        c = campaign[:, None, :].expand(-1, x.shape[1], -1)
        return self.head(torch.cat([self.dropout(h), c], dim=-1)).squeeze(-1)  # (batch, weeks)


def train_fold(X, C, y, train_idx, seed):
    torch.manual_seed(seed)
    tr, va = train_test_split(train_idx, test_size=0.15, stratify=y[train_idx], random_state=SEED)
    model = WeeklyLSTM(X.shape[2], C.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-3)
    # 뒤 주차일수록 정보가 많으므로 손실 가중치를 조금 더 준다.
    weights = torch.linspace(0.5, 1.5, N_WEEKS)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    Xt, Ct, yt = torch.tensor(X), torch.tensor(C), torch.tensor(y, dtype=torch.float32)

    def step_loss(idx):
        logits = model(Xt[idx], Ct[idx])
        target = yt[idx][:, None].expand_as(logits)
        return (loss_fn(logits, target) * weights).mean()

    best, best_state, wait = float("inf"), None, 0
    rng = np.random.default_rng(seed)
    for _ in range(80):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), 128):
            opt.zero_grad()
            loss = step_loss(torch.tensor(order[i : i + 128]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = step_loss(torch.tensor(va)).item()
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    torch.set_num_threads(int(os.environ.get("LSTM_THREADS", "4")))
    weekly, users = load()
    raw, ids = sequences(weekly)
    assert list(ids) == users.user_id.tolist()
    seq = transform(raw)
    y = users.churned.to_numpy()
    C = campaign_onehot(users.campaign).astype(np.float32)
    C_none = np.zeros_like(C)

    risk = np.zeros((len(users), N_WEEKS))
    for k, (train_idx, test_idx) in enumerate(folds(users)):
        mean = seq[train_idx].reshape(-1, seq.shape[2]).mean(axis=0)
        std = seq[train_idx].reshape(-1, seq.shape[2]).std(axis=0) + 1e-6
        X = ((seq - mean) / std).astype(np.float32)
        model = train_fold(X, C, y, train_idx, SEED + k)
        with torch.no_grad():
            logits = model(torch.tensor(X[test_idx]), torch.tensor(C_none[test_idx]))
            risk[test_idx] = torch.sigmoid(logits).numpy()
        print(f"fold {k + 1}: 8주차 AUC {roc_auc_score(y[test_idx], risk[test_idx, -1]):.3f}")

    share = float((pd.read_csv("artifacts/predictions.csv").risk >= FLAG_THRESHOLD).mean())
    curve = []
    for t in range(1, N_WEEKS + 1):
        Ft = build_features(weekly, upto=t).loc[users.user_id]
        lgbm_risk, _, _ = oof_predict(Ft, users)
        base = baseline_predict(Ft[["login_recent"]], users)
        row = {"week": t}
        for name, score in [("lstm", risk[:, t - 1]), ("lightgbm", lgbm_risk), ("baseline", base)]:
            row[f"{name}_auc"] = float(roc_auc_score(y, score))
            row[f"{name}_recall"] = recall_at_share(y, score, share)[0]
        curve.append(row)
        print({k: round(v, 3) for k, v in row.items()})
    save_json("lstm_curve.json", {"flag_share": share, "curve": curve})

    out = pd.DataFrame(risk, columns=[f"week{t}" for t in range(1, N_WEEKS + 1)])
    out.insert(0, "user_id", users.user_id)
    save_csv("lstm_weekly_risk.csv", out)


if __name__ == "__main__":
    main()
