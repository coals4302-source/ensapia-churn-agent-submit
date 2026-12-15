"""대상 조건 안에서 비교하는 보완 추정과 이탈 이유별 집단 효과 (Causal Forest, DR-Learner 그대로).

main 추정(train_causal)은 12개 처치를 한 모형에서 다루고 모든 이용자를 쓴다. 보상마다 대상 조건에 해당하지 않는
이용자는 (가상 데이터에서) 효과가 0이라 추정만 흐려진다. 여기서는 보상 하나마다:
  - 대상 조건에 해당하는 이용자 중 그 보상을 받은 쪽과 지원 없음 쪽만 모아 학습한다 (같은 Causal Forest, 같은 DR-Learner).
  - 대상 조건에 해당하는 모든 이용자의 효과를 교차 적합으로 추정한다(그 이용자를 학습에 쓰지 않음).
  - 이탈 이유별 집단(memory.segments)의 평균 효과와 95% 구간을 낸다.
      Causal Forest: 모형의 ate_interval, 5개 폴드를 n 가중으로 합침(폴드별 모형은 학습 데이터가 겹쳐 구간이 조금 좁게 나올 수 있음).
      DR-Learner: 그 방법의 가성 결과(이중 강건 점수) 평균 +-1.96 SE (정규 근사).
  - 해피 지급형·티켓형·편의 기능형 묶음 단위 보조 분석(DR 점수만).
효과 부호: 양수 = 이탈 확률이 그만큼 줄어듦. 모든 효과는 가상 데이터의 값이며 실제 효과가 아니다.

실행: python -m ml.train_groups   (train_classifier·train_causal 뒤)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from churn_agent import memory, rewards
from churn_agent.config import CONTROL, SEED, SUPPORT_LABELS, SUPPORTS, SYNTH_DIR
from ml.causal import make
from ml.common import save_csv, save_json
from ml.features import FEATURES, build_features, load

BUNDLES = {
    "해피 지급형": ["birthday_reward", "maintenance_comp", "happy_mission", "returning_happy"],
    "티켓형": ["exchange_ticket", "free_ticket", "veteran_reward", "newbie_reward", "event_gacha_comp"],
    "편의 기능형": ["outfit_rec", "friend_rec", "ad_free_pass"],
}
Z = 1.959964


def folds_for(T, Y, n_splits=5):
    strata = pd.Series(T).astype(str) + "_" + pd.Series(Y).astype(str)
    k = int(min(n_splits, strata.value_counts().min()))
    if k >= 2:
        return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(T)), strata))
    return list(KFold(min(n_splits, len(T)), shuffle=True, random_state=SEED).split(np.zeros(len(T))))


def dr_scores(X, T1, Y, folds):
    """교차 적합한 이중 강건 점수 (이탈 감소폭 = 지원 없음 이탈 - 지원 시 이탈)."""
    psi = np.zeros(len(Y))
    p = T1.mean()
    for tr, te in folds:
        mu = {}
        for a in (0, 1):
            rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.5, random_state=SEED, n_jobs=-1)
            idx = tr[T1[tr] == a]
            if len(np.unique(Y[idx])) < 2:
                mu[a] = np.full(len(te), Y[idx].mean() if len(idx) else Y[tr].mean())
            else:
                mu[a] = rf.fit(X[idx], Y[idx]).predict_proba(X[te])[:, 1]
        psi[te] = (mu[0] - mu[1]) + (1 - T1[te]) * (Y[te] - mu[0]) / (1 - p) - T1[te] * (Y[te] - mu[1]) / p
    return psi


def mean_ci(v):
    n = len(v)
    if n < 2:
        return (float(np.mean(v)) if n else np.nan), np.nan, np.nan
    m, se = float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(n))
    return m, m - Z * se, m + Z * se


def combine(parts):
    """폴드별 (n, 평균, SE)를 n 가중으로 합친다."""
    parts = [p for p in parts if p[0] > 0 and np.isfinite(p[2])]
    if not parts:
        return np.nan, np.nan, np.nan
    n = np.array([p[0] for p in parts], float)
    w = n / n.sum()
    mean = float((w * np.array([p[1] for p in parts])).sum())
    se = float(np.sqrt((w**2 * np.array([p[2] for p in parts]) ** 2).sum()))
    return mean, mean - Z * se, mean + Z * se


def fit_reward(support, X, T, Y, elig, groups):
    """보상 하나: 대상 조건 이용자 중 (그 보상, 지원 없음)만 학습, 대상 전원의 효과를 교차 적합으로 추정."""
    E = np.where(elig)[0]                                   # 대상 이용자 전체
    S = np.where(elig & np.isin(T, [CONTROL, support]))[0]  # 그중 학습에 쓰는 이용자
    T1_S = (T[S] == support).astype(int)
    folds_S = folds_for(T[S], Y[S])
    # 대상 이용자 전체를 폴드에 배정: 학습 폴드 밖의 이용자만 예측에 쓴다
    fold_of = np.full(len(T), -1)
    for k, (_, te) in enumerate(folds_S):
        fold_of[S[te]] = k
    rest = np.setdiff1d(E, S)
    fold_of[rest] = np.random.default_rng(SEED).integers(0, len(folds_S), len(rest))
    cats = [CONTROL, support]
    out = {m: np.full(len(T), np.nan) for m in ("causal_forest", "dr_learner")}
    low, high = np.full(len(T), np.nan), np.full(len(T), np.nan)
    ate_parts = {g: [] for g in groups}
    for k, (tr, _) in enumerate(folds_S):
        train = S[tr]
        pred = np.where(elig & (fold_of == k))[0]
        for method in out:
            est = make(method, cats, SEED, True)
            est.fit(Y[train], T[train], X=X[train])
            out[method][pred] = -np.ravel(est.effect(X[pred], T0=CONTROL, T1=support))
            if method == "causal_forest":
                lb, ub = est.effect_interval(X[pred], T0=CONTROL, T1=support, alpha=0.05)
                low[pred], high[pred] = -np.ravel(ub), -np.ravel(lb)
                for g, mask in groups.items():
                    members = pred[mask[pred]]
                    if len(members) >= 5:
                        lo, hi = est.ate_interval(X[members], T0=CONTROL, T1=support, alpha=0.05)
                        mean = -float(np.ravel(est.ate(X[members], T0=CONTROL, T1=support))[0])
                        se = (float(np.ravel(hi)[0]) - float(np.ravel(lo)[0])) / (2 * Z)
                        ate_parts[g].append((len(members), mean, se))
    psi = np.full(len(T), np.nan)
    psi[S] = dr_scores(X[S], T1_S, Y[S], folds_S)
    return E, S, out, low, high, ate_parts, psi


def main():
    weekly, users = load()
    feats = build_features(weekly).loc[users.user_id]
    X = feats[FEATURES].to_numpy(float)
    T, Y = users.campaign.to_numpy(), users.churned.to_numpy()
    truth = pd.read_csv(SYNTH_DIR / "truth.csv").sort_values("user_id").reset_index(drop=True)
    tau_true = {s: truth[f"tau_{s}"].to_numpy() for s in SUPPORTS}
    main_fx = pd.read_csv("artifacts/effects.csv").set_index("user_id").loc[users.user_id]
    main_iv = pd.read_csv("artifacts/effect_intervals.csv").set_index("user_id").loc[users.user_id]
    seg = memory.segments().reindex(users.user_id).to_numpy()
    seg_names = [s for s in pd.Series(seg).value_counts().index]
    groups_all = {"전체": np.ones(len(users), bool), **{f"이유: {s}": seg == s for s in seg_names}}

    within = pd.DataFrame({"user_id": users.user_id})
    metrics, rows = {"per_reward": {}, "note": "가상 데이터. 효과·구간은 실제 효과가 아니다."}, []
    psi_all = {}
    for support in SUPPORTS:
        elig = feats.apply(lambda r: rewards.eligible(support, r), axis=1).to_numpy()
        E, S, fx, low, high, ate_parts, psi = fit_reward(support, X, T, Y, elig, groups_all)
        psi_all[support] = (psi, elig)
        for m in fx:
            within[f"{support}__{m}"] = fx[m]
        within[f"{support}__low"], within[f"{support}__high"] = low, high

        truth_e = tau_true[support][E]
        def stats(est):
            e = est[E]
            return {"pehe": float(np.sqrt(np.mean((e - truth_e) ** 2))),
                    "corr": float(np.corrcoef(e, truth_e)[0, 1]) if np.std(e) > 0 and np.std(truth_e) > 0 else None,
                    "ate_est": float(np.mean(e)), "ate_true": float(np.mean(truth_e))}
        mlow, mhigh = main_iv[f"{support}__low"].to_numpy(), main_iv[f"{support}__high"].to_numpy()
        metrics["per_reward"][support] = {
            "n_eligible": int(len(E)), "n_treated": int((T[S] == support).sum()), "n_control": int((T[S] == CONTROL).sum()),
            "within": {"causal_forest": stats(fx["causal_forest"]), "dr_learner": stats(fx["dr_learner"])},
            "main": {"causal_forest": stats(main_fx[f"causal_forest__{support}"].to_numpy()),
                     "dr_learner": stats(main_fx[f"dr_learner__{support}"].to_numpy())},
            "weak_share": {"main": float((mlow[E] <= 0).mean()), "within": float((low[E] <= 0).mean())},
            "width": {"main": float((mhigh[E] - mlow[E]).mean()), "within": float((high[E] - low[E]).mean())},
        }
        print(support, {k: v for k, v in metrics["per_reward"][support].items() if k in ("n_eligible", "n_treated", "weak_share", "width")}, flush=True)
        for g, mask in groups_all.items():
            members = E[mask[E]]
            if len(members) == 0:
                continue
            cf = combine(ate_parts[g])
            psi_g = psi[S][mask[S]]
            dr = mean_ci(psi_g)
            t_mean = float(tau_true[support][members].mean())
            rows.append({"support": support, "group": g, "n_eligible": len(members), "n_labeled": int(len(psi_g)),
                         "cf_ate": cf[0], "cf_low": cf[1], "cf_high": cf[2],
                         "dr_ate": dr[0], "dr_low": dr[1], "dr_high": dr[2], "true_ate": t_mean})
    save_csv("within_effects.csv", within)

    # 묶음 단위 보조 분석 (DR 점수, 대상 조건에 해당하는 이용자만)
    brow = []
    for bname, members_s in BUNDLES.items():
        elig_any = np.zeros(len(users), bool)
        elig_assigned = np.zeros(len(users), bool)
        for s in members_s:
            e = psi_all[s][1]
            elig_any |= e
            elig_assigned |= e & (T == s)
        pop = elig_any & ((T == CONTROL) | elig_assigned)
        idx = np.where(pop)[0]
        T1 = elig_assigned[idx].astype(int)
        fold = folds_for(T[idx], Y[idx])
        psi = np.zeros(len(idx))
        for tr, te in fold:
            prop = LogisticRegression(max_iter=2000, C=0.1).fit(X[idx][tr], T1[tr]).predict_proba(X[idx][te])[:, 1]
            prop = np.clip(prop, 0.03, 0.97)
            mu = {}
            for a in (0, 1):
                sub = tr[T1[tr] == a]
                rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.5, random_state=SEED, n_jobs=-1)
                mu[a] = rf.fit(X[idx][sub], Y[idx][sub]).predict_proba(X[idx][te])[:, 1]
            t, y = T1[te], Y[idx][te]
            psi[te] = (mu[0] - mu[1]) + (1 - t) * (y - mu[0]) / (1 - prop) - t * (y - mu[1]) / prop
        for g, mask in groups_all.items():
            sel = mask[idx]
            if sel.sum() >= 20:
                m, lo, hi = mean_ci(psi[sel])
                brow.append({"bundle": bname, "group": g, "n": int(sel.sum()), "n_treated": int(T1[sel].sum()),
                             "dr_ate": m, "dr_low": lo, "dr_high": hi})
    save_csv("group_effects.csv", pd.DataFrame(rows))
    save_csv("bundle_effects.csv", pd.DataFrame(brow))

    rr = metrics["per_reward"]
    tot = lambda key, w: float(np.average([rr[s][key][w] for s in SUPPORTS], weights=[rr[s]["n_eligible"] for s in SUPPORTS]))
    metrics["weak_share_weighted"] = {"main": tot("weak_share", "main"), "within": tot("weak_share", "within")}
    metrics["width_weighted"] = {"main": tot("width", "main"), "within": tot("width", "within")}
    g = pd.DataFrame(rows)
    ok = g[(g.n_labeled >= 20) & g.cf_low.notna()]
    metrics["groups"] = {
        "n_cells": int(len(g)), "n_cells_with_20_labeled": int(len(ok)),
        "cf_zero_included": float(((ok.cf_low <= 0) & (ok.cf_high >= 0)).mean()),
        "cf_covers_true": float(((ok.cf_low <= ok.true_ate) & (ok.true_ate <= ok.cf_high)).mean()),
        "dr_zero_included": float(((ok.dr_low <= 0) & (ok.dr_high >= 0)).mean()),
        "dr_covers_true": float(((ok.dr_low <= ok.true_ate) & (ok.true_ate <= ok.dr_high)).mean()),
    }
    save_json("within_metrics.json", metrics)
    print(metrics["weak_share_weighted"], metrics["width_weighted"], metrics["groups"])


if __name__ == "__main__":
    main()
