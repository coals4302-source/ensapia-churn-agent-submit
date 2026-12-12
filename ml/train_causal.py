"""지원별 효과 추정(Causal Forest, DR-Learner), 정답 대비 평가, 민감도 분석.

실행: python -m ml.train_causal
"""
import numpy as np
import pandas as pd

from churn_agent.config import ARMS, SEED, SUPPORT_LABELS, SUPPORTS, SYNTH_DIR
from ml.causal import METHODS, crossfit_effects
from ml.common import folds, save_csv, save_json
from ml.features import FEATURES, build_features, load


def best_arm(tau):
    """지원 없음(0)까지 포함해 효과가 가장 큰 선택의 번호 (ARMS 순서)."""
    return np.column_stack([np.zeros(len(tau)), tau]).argmax(axis=1)


def policy_value(choice, tau_true):
    """선택대로 지원했을 때 평균 이탈 확률 감소폭 (정답 기준)."""
    full = np.column_stack([np.zeros(len(tau_true)), tau_true])
    return float(full[np.arange(len(full)), choice].mean())


def evaluate(tau_hat, tau_true):
    err = tau_hat - tau_true
    choice, truth_choice = best_arm(tau_hat), best_arm(tau_true)
    return {
        "pehe": {a: float(np.sqrt((err[:, j] ** 2).mean())) for j, a in enumerate(SUPPORTS)},
        "pehe_mean": float(np.sqrt((err**2).mean(axis=0)).mean()),
        "corr": {a: float(np.corrcoef(tau_hat[:, j], tau_true[:, j])[0, 1]) for j, a in enumerate(SUPPORTS)},
        "ate_estimated": {a: float(tau_hat[:, j].mean()) for j, a in enumerate(SUPPORTS)},
        "ate_true": {a: float(tau_true[:, j].mean()) for j, a in enumerate(SUPPORTS)},
        "best_match": float((choice == truth_choice).mean()),
        "policy_value": policy_value(choice, tau_true),
    }


def references(users, tau_true, splits):
    """비교 기준: 모두에게 같은 효과(집단 평균 차이)를 준다고 가정, 무작위 선택."""
    T, Y = users.campaign.to_numpy(), users.churned.to_numpy()
    const = np.zeros_like(tau_true)
    for train_idx, test_idx in splits:
        base = Y[train_idx][T[train_idx] == "none"].mean()
        for j, a in enumerate(SUPPORTS):
            const[test_idx, j] = base - Y[train_idx][T[train_idx] == a].mean()
    const_eval = evaluate(const, tau_true)
    rng = np.random.default_rng(SEED)
    random_choice = rng.integers(1, len(ARMS), len(users))
    truth_choice = best_arm(tau_true)
    return {
        "same_effect_for_all": {k: const_eval[k] for k in ["pehe_mean", "best_match", "policy_value"]},
        "random_support": {
            "best_match": float((random_choice == truth_choice).mean()),
            "policy_value": policy_value(random_choice, tau_true),
        },
        "oracle_policy_value": policy_value(truth_choice, tau_true),
    }


def biased_assignment(truth, seed):
    """민감도: 위험해 보이는 이용자에게 지원을 더 많이 준(무작위가 아닌) 과거를 흉내 낸다.
    배정은 관측되지 않는 숨은 원인에 좌우되므로 모델은 완전히 보정할 수 없다."""
    rng = np.random.default_rng(seed)
    hidden = truth.p_none.to_numpy()
    p_support = np.clip(0.35 + 1.2 * (hidden - hidden.mean()), 0.05, 0.95)
    treated = rng.random(len(truth)) < p_support
    arm = np.where(treated, rng.choice(SUPPORTS, len(truth)), "none")
    p = truth[[f"p_{a}" for a in ARMS]].to_numpy()
    idx = np.array([ARMS.index(a) for a in arm])
    y = (rng.random(len(truth)) < p[np.arange(len(truth)), idx]).astype(int)
    return arm, y


def sensitivity(X, users, truth, tau_true, splits, base_tau):
    T, Y = users.campaign.to_numpy(), users.churned.to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []

    def add(scenario, method, tau_hat, idx=None, note=""):
        t_true = tau_true if idx is None else tau_true[idx]
        e = evaluate(tau_hat, t_true)
        ate_bias = np.mean([abs(e["ate_estimated"][a] - e["ate_true"][a]) for a in SUPPORTS])
        rows.append(
            {"scenario": scenario, "method": METHODS[method], "pehe_mean": e["pehe_mean"],
             "best_match": e["best_match"], "ate_abs_error": float(ate_bias),
             "mean_abs_effect": float(np.abs(tau_hat.mean(axis=0)).mean()), "note": note}
        )

    shuffled = rng.permutation(T)
    X_noise = X.assign(random_noise=rng.normal(size=len(X)))
    X_drop = X.drop(columns=["dup_rate"])
    half = np.sort(rng.choice(len(users), len(users) // 2, replace=False))
    bias_T, bias_Y = biased_assignment(truth, SEED + 7)

    for method in METHODS:
        add("기본", method, base_tau[method])
        for s in (1, 2):
            add(f"난수 시드 변경 {s}", method, crossfit_effects(method, X, T, Y, ARMS, splits, seed=SEED + s))
        add("플라시보: 배정을 뒤섞음", method, crossfit_effects(method, X, shuffled, Y, ARMS, splits),
            note="평균 효과가 0에 가까워야 정상")
        add("무의미한 변수 추가", method, crossfit_effects(method, X_noise, T, Y, ARMS, splits))
        sub = users.iloc[half].reset_index(drop=True)
        add("표본 절반(2,500명)", method,
            crossfit_effects(method, X.iloc[half], T[half], Y[half], ARMS, folds(sub)), idx=half)
        add("핵심 변수 제거(중복률)", method, crossfit_effects(method, X_drop, T, Y, ARMS, splits))
        add("비무작위 배정(숨은 교란)", method,
            crossfit_effects(method, X, bias_T, bias_Y, ARMS, splits, randomized=False),
            note="위험한 이용자에게 지원이 몰린 경우")
        print(f"{METHODS[method]} 민감도 분석 완료")
    return pd.DataFrame(rows)


def main():
    weekly, users = load()
    X = build_features(weekly).loc[users.user_id].reset_index(drop=True)[FEATURES]
    truth = pd.read_csv(SYNTH_DIR / "truth.csv").sort_values("user_id").reset_index(drop=True)
    assert (truth.user_id == users.user_id).all()
    tau_true = truth[[f"tau_{a}" for a in SUPPORTS]].to_numpy()
    splits = folds(users)

    taus, results = {}, {"methods": {}, "labels": SUPPORT_LABELS}
    for method in METHODS:
        taus[method] = crossfit_effects(method, X, users.campaign, users.churned, ARMS, splits)
        results["methods"][method] = evaluate(taus[method], tau_true)
        r = results["methods"][method]
        print(METHODS[method], f"PEHE {r['pehe_mean']:.4f} 최선 일치 {r['best_match']:.3f} 정책가치 {r['policy_value']:.4f}")
    results["references"] = references(users, tau_true, splits)
    print(results["references"])

    a, b = taus["causal_forest"], taus["dr_learner"]
    results["agreement"] = {
        "same_best": float((best_arm(a) == best_arm(b)).mean()),
        "corr": {s: float(np.corrcoef(a[:, j], b[:, j])[0, 1]) for j, s in enumerate(SUPPORTS)},
    }
    save_json("causal_metrics.json", results)

    out = pd.DataFrame({"user_id": users.user_id})
    for method, tau in taus.items():
        for j, s in enumerate(SUPPORTS):
            out[f"{method}__{s}"] = tau[:, j]
    save_csv("effects.csv", out)

    table = sensitivity(X, users, truth, tau_true, splits, taus)
    save_csv("sensitivity.csv", table)
    print(table.drop(columns="note").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
