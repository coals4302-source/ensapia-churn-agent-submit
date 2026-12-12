"""실제 무작위 실험 데이터 검증 공용 코드 (Orange Belgium, Hillstrom).

y 는 '나쁜 결과'(이탈, 방문 안 함)를 1로 둔다. 효과 tau > 0 이면 지원이 나쁜 결과를 그만큼 줄인다.
"""
import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from churn_agent.config import SEED
from ml.causal import METHODS, crossfit_effects

SPLIT_SEEDS = [SEED, SEED + 1, SEED + 2]
N_RANDOM = 1000
Z = norm.ppf(0.975)


def curves(score, t, y):
    """점수 높은 순으로 지원했을 때의 누적 곡선. 값은 전체 1명당 막은 나쁜 결과 수.

    uplift: (대조군 비율 - 지원군 비율) x 지원 비율  -> 면적이 AUUC
    qini:   대조군 건수 x (지원군/대조군 인원) - 지원군 건수, 전체 인원으로 나눔
    """
    order = np.argsort(-score, kind="stable")
    t, y = t[order], y[order]
    n = len(y)
    nt = np.cumsum(t)
    nc = np.cumsum(1 - t)
    yt = np.cumsum(y * t)
    yc = np.cumsum(y * (1 - t))
    rate_t = np.divide(yt, nt, out=np.zeros(n), where=nt > 0)
    rate_c = np.divide(yc, nc, out=np.zeros(n), where=nc > 0)
    both = (nt > 0) & (nc > 0)
    k = np.arange(1, n + 1)
    uplift = np.where(both, (rate_c - rate_t) * k / n, 0.0)
    qini = np.where(both, yc * np.divide(nt, nc, out=np.zeros(n), where=nc > 0) - yt, 0.0) / n
    return uplift, qini


def metrics(score, t, y):
    uplift, qini = curves(score, t, y)
    frac = np.arange(1, len(y) + 1) / len(y)
    return float(uplift.mean()), float((qini - frac * qini[-1]).mean())


def _ci(est, se):
    lo, hi = est - Z * se, est + Z * se
    return {"estimate": float(est), "se": float(se), "low": float(lo), "high": float(hi),
            "p_value": float(2 * norm.sf(abs(est / se))) if se > 0 else None,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def average_effect(X, t, y, seed=SEED):
    """평균 효과(지원군 비율 - 대조군 비율)와 95% 신뢰구간: 평균 차이, 이중 강건(AIPW) 두 가지.

    음수면 지원이 나쁜 결과를 줄였다는 뜻. AIPW 결과 모델은 5-fold 교차 적합,
    배정 확률은 무작위 실험이므로 학습 fold의 지원 비율을 쓴다.
    """
    t, y = np.asarray(t), np.asarray(y)
    n1, n0 = int(t.sum()), int((1 - t).sum())
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    diff = _ci(p1 - p0, np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0))

    psi = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, t * 2 + y):
        e = t[train].mean()
        mu = {}
        for arm in (0, 1):
            idx = train[t[train] == arm]
            m = RandomForestClassifier(n_estimators=200, min_samples_leaf=40, max_features=0.5,
                                       random_state=seed, n_jobs=-1).fit(X[idx], y[idx])
            mu[arm] = m.predict_proba(X[test])[:, 1]
        tt, yy = t[test], y[test]
        psi[test] = mu[1] - mu[0] + tt * (yy - mu[1]) / e - (1 - tt) * (yy - mu[0]) / (1 - e)
    aipw = _ci(psi.mean(), psi.std(ddof=1) / np.sqrt(len(psi)))
    return {
        "n_treated": n1, "n_control": n0, "treated_share": float(t.mean()),
        "events_treated": int(y[t == 1].sum()), "events_control": int(y[t == 0].sum()),
        "rate_treated": float(p1), "rate_control": float(p0),
        "difference_in_means": diff, "aipw": aipw,
    }


def assignment_auc(X, t):
    """배정이 특징과 무관한지(무작위에 가까운지): AUC 0.5 근처면 무작위."""
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=50, random_state=SEED, n_jobs=-1)
    p_t = cross_val_predict(clf, X, t, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(t, p_t))


def evaluate_targeting(X, t, y, cache_dir, randomized=True, label=""):
    """Causal Forest·DR-Learner 점수로 대상을 고를 때의 Qini/AUUC를 분할 시드별로, 무작위 선정과 비교."""
    rng = np.random.default_rng(SEED)
    random_results = np.array([metrics(rng.random(len(y)), t, y) for _ in range(N_RANDOM)])
    result = {
        "random": {
            name: {"mean": float(random_results[:, i].mean()),
                   "low": float(np.quantile(random_results[:, i], 0.025)),
                   "high": float(np.quantile(random_results[:, i], 0.975))}
            for i, name in enumerate(["auuc", "qini"])
        },
        "methods": {},
        "curve": {"fraction": [round(x, 2) for x in np.linspace(0.01, 1, 100)]},
    }
    idx = (np.linspace(0.01, 1, 100) * len(y)).astype(int) - 1
    cache_dir.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        runs, qinis = [], []
        for seed in SPLIT_SEEDS:
            splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, t * 2 + y))
            # 오래 걸려서 중간 결과를 저장해 두고, 다시 실행하면 이어서 한다.
            cache = cache_dir / f"tau_{method}_{seed}.npy"
            if cache.exists():
                tau = np.load(cache)
            else:
                tau = crossfit_effects(method, X, t, y, [0, 1], splits, seed=seed,
                                       randomized=randomized, progress=True)[:, 0]
                np.save(cache, tau)
            auuc, qini = metrics(tau, t, y)
            runs.append({"seed": seed, "auuc": auuc, "qini": qini,
                         "p_value_qini": float((random_results[:, 1] >= qini).mean())})
            qinis.append(curves(tau, t, y)[1][idx])
            print(f"{label} {METHODS[method]} seed {seed}: AUUC {auuc:.5f} Qini {qini:.5f} "
                  f"p={runs[-1]['p_value_qini']:.3f}", flush=True)
        result["methods"][method] = {
            "runs": runs,
            "auuc": float(np.mean([r["auuc"] for r in runs])),
            "qini": float(np.mean([r["qini"] for r in runs])),
            "p_value_qini": float(np.mean([r["p_value_qini"] for r in runs])),
        }
        result["curve"][method] = [float(v) for v in np.mean(qinis, axis=0)]
    total = curves(rng.random(len(y)), t, y)[1][-1]
    result["curve"]["random"] = [float(total * f) for f in np.linspace(0.01, 1, 100)]
    return result
