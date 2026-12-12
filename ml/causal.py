"""EconML Causal Forest / DR-Learner 공용 코드.

효과의 부호: tau > 0 이면 그 지원이 이탈 확률을 그만큼 낮춘다.
"""
import numpy as np
from econml.dml import CausalForestDML
from econml.dr import DRLearner
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from churn_agent.config import SEED

METHODS = {"causal_forest": "Causal Forest", "dr_learner": "DR-Learner"}


def _propensity(randomized):
    # 무작위 배정이면 배정 확률은 특징과 무관하다.
    if randomized:
        return DummyClassifier(strategy="prior")
    return LogisticRegression(max_iter=2000, C=0.1)


def _outcome_model(seed):
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=40, max_features=0.5,
                                  random_state=seed, n_jobs=-1)


def make(method, categories, seed=SEED, randomized=True):
    if method == "causal_forest":
        return CausalForestDML(
            model_y=_outcome_model(seed),
            model_t=_propensity(randomized),
            discrete_treatment=True,
            discrete_outcome=True,
            categories=categories,
            n_estimators=1000,
            min_samples_leaf=20,
            max_samples=0.45,
            cv=5,
            random_state=seed,
        )
    if method == "dr_learner":
        return DRLearner(
            model_propensity=_propensity(randomized),
            model_regression=_outcome_model(seed),
            model_final=RandomForestRegressor(n_estimators=500, min_samples_leaf=100, max_features=0.7,
                                              random_state=seed, n_jobs=-1),
            discrete_outcome=True,
            categories=categories,
            cv=5,
            random_state=seed,
        )
    raise ValueError(method)


def crossfit_effects(method, X, T, Y, categories, splits, seed=SEED, randomized=True, progress=False):
    """각 이용자의 효과를 그 이용자를 학습에 쓰지 않은 모델로 추정. (n, 처치 수) 배열."""
    X, T, Y = np.asarray(X, dtype=float), np.asarray(T), np.asarray(Y)
    treatments = categories[1:]
    tau = np.zeros((len(Y), len(treatments)))
    for k, (train_idx, test_idx) in enumerate(splits, 1):
        if progress:
            print(f"  {METHODS[method]} seed {seed} fold {k}", flush=True)
        est = make(method, categories, seed, randomized)
        est.fit(Y[train_idx], T[train_idx], X=X[train_idx])
        for j, arm in enumerate(treatments):
            effect = est.effect(X[test_idx], T0=categories[0], T1=arm)
            tau[test_idx, j] = -np.ravel(effect)  # 이탈 감소폭
    return tau


def crossfit_intervals(X, T, Y, categories, splits, seed=SEED, alpha=0.05, randomized=True):
    """Causal Forest의 이용자별 효과와 (1-alpha) 신뢰구간. 교차 적합이라 그 이용자를 학습에 쓰지 않는다.

    모델 설정은 make("causal_forest")와 같다. 반환: (tau, low, high), 각각 (n, 처치 수). 부호는 이탈 감소폭.
    """
    X, T, Y = np.asarray(X, dtype=float), np.asarray(T), np.asarray(Y)
    treatments = categories[1:]
    tau, low, high = (np.zeros((len(Y), len(treatments))) for _ in range(3))
    for train_idx, test_idx in splits:
        est = make("causal_forest", categories, seed, randomized)
        est.fit(Y[train_idx], T[train_idx], X=X[train_idx])
        for j, arm in enumerate(treatments):
            point = np.ravel(est.effect(X[test_idx], T0=categories[0], T1=arm))
            lb, ub = est.effect_interval(X[test_idx], T0=categories[0], T1=arm, alpha=alpha)
            tau[test_idx, j] = -point
            low[test_idx, j] = -np.ravel(ub)
            high[test_idx, j] = -np.ravel(lb)
    return tau, low, high
