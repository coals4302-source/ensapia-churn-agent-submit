"""모델 성능: 분류, LSTM 주차별 곡선, 효과 추정(가상 정답·실제 데이터), 민감도."""
import altair as alt
import pandas as pd
import streamlit as st

from churn_agent.agent import METHOD_LABELS
from churn_agent.config import SUPPORT_LABELS, SUPPORTS
from churn_agent.data import load_artifact, load_json, load_users
from churn_agent.fairness import spender_threshold_table
from views.common import header

CURVE_NAMES = {"lstm": "LSTM", "lightgbm": "LightGBM", "baseline": "접속일만 보기"}


def classifier_tab():
    m = load_json("classifier_metrics.json")
    st.caption(f"가상 이용자 {m['n_users']:,}명 · 이탈률 {m['churn_rate']:.1%} · 5-fold 교차검증 · "
               f"재현율은 두 방법 모두 상위 {m['flag_share']:.1%}를 지목했을 때")
    rows = []
    for key, label in [("all", "전체"), ("control_only", "지원 없음 집단")]:
        for name, nm in [("model", "LightGBM"), ("baseline", "접속일만 보기")]:
            s = m[key][name]
            rows.append({"대상": label, "방법": nm, "AUC": round(s["auc"], 3),
                         "재현율": f"{s['recall']:.1%}", "정밀도": f"{s['precision']:.1%}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    diff = m["all"]["model"]["auc"] - m["all"]["baseline"]["auc"]
    st.info(f"단순 기준보다 AUC가 {diff:+.3f}입니다. 개선 폭은 작습니다. "
            "접속일 감소가 이탈과 가장 강하게 연결되기 때문이며, 모델은 여기에 더해 **이유**를 설명합니다.")

    if c := m.get("calibrator"):
        b, a = c["before"], c["after"]
        st.caption("위험도는 지원 없음 집단의 결과로 확률 보정(Platt, 교차 적합)한 값입니다. "
                   f"Brier 점수 {b['brier']:.4f} → {a['brier']:.4f} (작을수록 좋음), 예측 40~60% 구간의 예측과 실제 차이 "
                   f"{abs(b['mid_bin']['actual'] - b['mid_bin']['predicted']) * 100:.1f}%p → "
                   f"{abs(a['mid_bin']['actual'] - a['mid_bin']['predicted']) * 100:.1f}%p. 개선 폭은 작고 Brier 차이의 95% 구간이 0을 포함해 "
                   "개선이라고 단정하기 어렵습니다.")

    users = load_users()
    threshold_table(users)
    st.subheader("과금 구간별 이탈 포착")
    st.caption("가상 데이터 기준 · 지원 없음 집단의 교차검증 위험도(보정 결과가 있으면 보정 후 값) · 기본 등급 하한 이상을 지목. "
               "고액은 전체 가상 과금자의 8주 누적 과금액 70분위수를 초과한 경우입니다. "
               "AUC는 등급 하한과 무관한 구간별 값입니다.")
    st.dataframe(
        spender_threshold_table(users),
        column_config={
            "재현율": st.column_config.NumberColumn(format="percent"),
            "정밀도": st.column_config.NumberColumn(format="percent"),
            "AUC": st.column_config.NumberColumn(format="%.3f"),
        },
        hide_index=True,
        width="stretch",
    )
    left, right = st.columns(2)
    with left:
        st.subheader("전체 요인 중요도 (SHAP)")
        g = load_artifact("shap_global.csv")
        st.altair_chart(
            alt.Chart(g).mark_bar().encode(
                y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("mean_abs_shap:Q", title="평균 |SHAP|"),
            ).properties(height=420),
            width="stretch",
        )
    with right:
        st.subheader("예측 확률이 실제와 맞는가")
        cal = pd.DataFrame(m["calibration"])
        diag = pd.DataFrame({"predicted": [0, 1], "actual": [0, 1]})
        enc = dict(x=alt.X("predicted:Q", title="예측 위험도", scale=alt.Scale(domain=[0, 1])),
                   y=alt.Y("actual:Q", title="실제 이탈률", scale=alt.Scale(domain=[0, 1])))
        st.altair_chart(
            alt.Chart(diag).mark_line(strokeDash=[4, 4], color="gray").encode(**enc)
            + alt.Chart(cal).mark_line(point=True).encode(**enc, tooltip=["predicted", "actual", "n"]),
            width="stretch",
        )
        st.caption("지원 없음 집단 기준. 점선에 가까울수록 위험도 숫자를 그대로 믿을 수 있습니다.")


def threshold_table(users):
    st.subheader("'경고' 기준을 바꾸면 (민감도)")
    control = users[users.campaign == "none"]
    rows = []
    for t in [0.30, 0.35, 0.40, 0.45, 0.50]:
        flagged = control.risk >= t
        rows.append({"기준": f"{t:.0%}", "대상 인원(전체)": int((users.risk >= t).sum()),
                     "이탈자 중 포착": f"{control.churned[flagged].sum() / control.churned.sum():.1%}",
                     "대상 중 실제 이탈": f"{control.churned[flagged].mean():.1%}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("지원 없음 집단 기준. 기준을 낮추면 더 많이 찾지만 잘못 지목도 늘어납니다.")


def lstm_tab():
    data = load_json("lstm_curve.json")
    curve = pd.DataFrame(data["curve"])
    for metric, title in [("auc", "AUC"), ("recall", "재현율")]:
        long = curve.melt(id_vars="week", value_vars=[f"{k}_{metric}" for k in CURVE_NAMES],
                          var_name="방법", value_name=title)
        long["방법"] = long["방법"].map(lambda v: CURVE_NAMES[v.split("_")[0]])
        st.subheader(f"몇 주차까지 보면 얼마나 맞히나 — {title}")
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("week:O", title="사용한 기록 (1주차부터 N주차까지)"),
                y=alt.Y(f"{title}:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("방법:N", legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["week", "방법", alt.Tooltip(f"{title}:Q", format=".3f")],
            ).properties(height=300),
            width="stretch",
        )
    st.dataframe(curve.round(3), hide_index=True, width="stretch")
    st.caption("예측 대상은 항상 '8주차 이후 14일 미접속'입니다. 주차가 이를수록 대상 시점까지 멀어 어렵습니다.")


# 보상 4종일 때의 기록값 (f2d2c42의 artifacts). 가상 데이터 기준이며 실제 효과가 아니다.
PREVIOUS = {"auc": 0.7397, "pehe_cf": 0.0915, "pehe_dr": 0.1193, "best_cf": 0.478, "best_dr": 0.422}


def rewards_and_before_after():
    """보상 12종 표(대응 불만·타깃 원인·대상 조건·비용 가정)와 보상 확장 전후 지표."""
    from churn_agent import rewards
    from churn_agent.config import CAUSE_LABELS
    st.subheader("보상 12종: 대응하는 불만 · 타깃 원인 · 대상 조건 · 비용 가정")
    st.caption("**가상 데이터 가정값이며 실험 전에는 확인할 수 없습니다.** 금액·수량·효과는 실제 서비스 값이 아닙니다 (해피 1 ≈ 0.55원 가정). "
               "운영자 소통은 보상이 아니라 문의 답변 승인 흐름입니다.")
    st.dataframe([{"지원": SUPPORT_LABELS[k], "내용": v["content"], "대응하는 불만": v["complaint"],
                   "타깃 원인": CAUSE_LABELS.get(v["cause"], v["cause"]), "대상 조건": v["target"],
                   "비용 가정(1명, 원)": v["cost"]} for k, v in rewards.CATALOG.items()],
                 hide_index=True, width="stretch")
    cm, am = load_json("causal_metrics.json"), load_json("classifier_metrics.json")
    st.subheader("보상 확장 전후 지표 (4종 → 12종, 가상 데이터)")
    cf, dr = cm["methods"]["causal_forest"], cm["methods"]["dr_learner"]
    st.dataframe([
        {"지표": "이탈 예측 AUC (LightGBM, 전체)", "이전 (4종)": PREVIOUS["auc"], "새 (12종)": round(am["all"]["model"]["auc"], 4)},
        {"지표": "Causal Forest PEHE (작을수록 좋음)", "이전 (4종)": PREVIOUS["pehe_cf"], "새 (12종)": round(cf["pehe_mean"], 4)},
        {"지표": "DR-Learner PEHE (작을수록 좋음)", "이전 (4종)": PREVIOUS["pehe_dr"], "새 (12종)": round(dr["pehe_mean"], 4)},
        {"지표": "Causal Forest 최선 지원 일치율", "이전 (4종)": f"{PREVIOUS['best_cf']:.1%}", "새 (12종)": f"{cf['best_match']:.1%}"},
        {"지표": "DR-Learner 최선 지원 일치율", "이전 (4종)": f"{PREVIOUS['best_dr']:.1%}", "새 (12종)": f"{dr['best_match']:.1%}"},
    ], hide_index=True, width="stretch")
    st.caption("처치가 4개에서 12개로 늘어 처치당 표본이 줄었고 효과 추정은 나빠졌습니다. 방법(Causal Forest, DR-Learner, LightGBM, LSTM)은 바꾸지 않았습니다. "
               "SHAP은 이탈 예측 변수의 기여도이며 보상 효과가 아닙니다. 보상 효과는 Causal Forest의 추정치입니다.")


def causal_tab():
    m = load_json("causal_metrics.json")
    ref = m["references"]
    rewards_and_before_after()
    st.subheader("1단계: 정답이 있는 검증 (가상 데이터)")
    rows = []
    for key, label in METHOD_LABELS.items():
        r = m["methods"][key]
        rows.append({"방법": label, "PEHE (작을수록 좋음)": round(r["pehe_mean"], 4),
                     "최선의 지원을 맞힌 비율": f"{r['best_match']:.1%}",
                     "고른 대로 지원 시 이탈 감소(%p)": round(r["policy_value"] * 100, 2)})
    same = ref["same_effect_for_all"]
    rows.append({"방법": "기준: 모두에게 같은 효과로 가정", "PEHE (작을수록 좋음)": round(same["pehe_mean"], 4),
                 "최선의 지원을 맞힌 비율": f"{same['best_match']:.1%}",
                 "고른 대로 지원 시 이탈 감소(%p)": round(same["policy_value"] * 100, 2)})
    rnd = ref["random_support"]
    rows.append({"방법": "기준: 무작위로 지원 선택", "PEHE (작을수록 좋음)": None,
                 "최선의 지원을 맞힌 비율": f"{rnd['best_match']:.1%}",
                 "고른 대로 지원 시 이탈 감소(%p)": round(rnd["policy_value"] * 100, 2)})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"정답을 알고 고를 때의 이탈 감소는 {ref['oracle_policy_value'] * 100:.2f}%p. "
               f"두 방법이 같은 지원을 고른 비율은 {m['agreement']['same_best']:.1%}.")

    detail = []
    for key, label in METHOD_LABELS.items():
        r = m["methods"][key]
        for s in SUPPORTS:
            detail.append({"지원": SUPPORT_LABELS[s], "방법": label, "PEHE": round(r["pehe"][s], 4),
                           "정답과의 상관": round(r["corr"][s], 2),
                           "평균 효과 추정(%p)": round(r["ate_estimated"][s] * 100, 1),
                           "평균 효과 정답(%p)": round(r["ate_true"][s] * 100, 1)})
    st.dataframe(pd.DataFrame(detail).sort_values(["지원", "방법"]), hide_index=True, width="stretch")

    within_block()

    st.subheader("민감도 분석")
    s = load_artifact("sensitivity.csv")
    s = s.rename(columns={"scenario": "조건", "method": "방법", "pehe_mean": "PEHE",
                          "best_match": "최선 일치율", "ate_abs_error": "평균 효과 오차",
                          "mean_abs_effect": "평균 효과 크기", "note": "설명"})
    st.dataframe(s.round(4).fillna(""), hide_index=True, width="stretch")
    st.caption("'플라시보'와 '비무작위 배정'의 PEHE·일치율은 일부러 망가뜨린 조건의 값입니다. "
               "플라시보는 평균 효과 크기가 0에 가까워야 정상입니다.")


def _ci_text(mean, low, high):
    if pd.isna(mean):
        return "-"
    return f"{mean * 100:+.1f}%p ({low * 100:+.1f} ~ {high * 100:+.1f})" if pd.notna(low) else f"{mean * 100:+.1f}%p"


def within_block():
    """대상 조건 안에서 비교한 보완 추정과 이탈 이유별 집단 효과 (ml/train_groups.py). 가상 데이터 기준."""
    m = load_json("within_metrics.json")
    groups = load_artifact("group_effects.csv")
    if not m or groups is None:
        return
    st.subheader("보완: 대상 조건 안에서 비교한 추정 (같은 Causal Forest·DR-Learner)")
    st.caption("보상마다 대상 조건에 해당하는 이용자 중 그 보상을 받은 쪽과 지원 없음 쪽만 모아 다시 추정했습니다. "
               "**가상 데이터이며 실제 효과가 아닙니다.** 구간이 0을 포함하는 보상도 지우지 않고 그대로 보여 줍니다.")
    rows = []
    for s_, r in m["per_reward"].items():
        rows.append({"보상": SUPPORT_LABELS[s_], "대상 이용자": r["n_eligible"], "받은 쪽/지원 없음": f"{r['n_treated']}/{r['n_control']}",
                     "근거 약함 비율 (전체 모형 → 대상 안 비교)": f"{r['weak_share']['main']:.0%} → {r['weak_share']['within']:.0%}",
                     "평균 구간 폭 (%p)": f"{r['width']['main'] * 100:.1f} → {r['width']['within'] * 100:.1f}",
                     "CF PEHE (전 → 후)": f"{r['main']['causal_forest']['pehe']:.3f} → {r['within']['causal_forest']['pehe']:.3f}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    w = m["weak_share_weighted"]
    st.caption(f"대상 인원으로 가중한 근거 약함 비율: {w['main']:.0%} → {w['within']:.0%}. 구간 폭도 함께 줄었는지는 표를 보세요.")

    st.subheader("이탈 이유별 집단의 평균 효과와 95% 구간")
    names = {SUPPORT_LABELS[s_]: s_ for s_ in SUPPORTS}
    pick = names[st.selectbox("보상", list(names), key="group_support")]
    g = groups[groups.support == pick]
    out = []
    for r in g.itertuples():
        weak = pd.notna(r.cf_low) and r.cf_low <= 0 <= r.cf_high
        out.append({"집단": r.group, "대상 이용자": r.n_eligible, "비교에 쓴 인원": r.n_labeled,
                    "Causal Forest 평균 효과 (95% 구간)": _ci_text(r.cf_ate, r.cf_low, r.cf_high),
                    "DR-Learner 평균 효과 (95% 구간)": _ci_text(r.dr_ate, r.dr_low, r.dr_high),
                    "근거": "약함 (구간이 0 포함)" if weak else ("충분" if pd.notna(r.cf_low) else "표본 부족")})
    st.dataframe(out, hide_index=True, width="stretch")
    st.caption("이유 집단은 SHAP에서 위험을 가장 많이 높인 원인입니다(접속 변수는 제외). 효과의 부호는 양수 = 이탈이 줄어듦. "
               "Causal Forest 구간은 폴드별 모형의 ate_interval을 합쳐 약간 좁을 수 있고, DR-Learner 구간은 이중 강건 점수의 정규 근사입니다.")
    bundle = load_artifact("bundle_effects.csv")
    if bundle is not None and len(bundle):
        with st.expander("보상 묶음(해피 지급형·티켓형·편의 기능형) 단위 보조 분석"):
            b = bundle[bundle.group == "전체"]
            st.dataframe([{"묶음": r.bundle, "인원": r.n, "받은 쪽": r.n_treated,
                           "평균 효과 (95% 구간, DR 점수)": _ci_text(r.dr_ate, r.dr_low, r.dr_high)} for r in b.itertuples()],
                         hide_index=True, width="stretch")
            st.caption("묶음 = 그 묶음의 보상을 받고 대상 조건에도 해당하는 이용자 대 지원 없음 이용자. 집단별 값은 artifacts/bundle_effects.csv.")


def ate_line(a):
    """평균 효과 한 줄: 추정치와 95% 신뢰구간 (%p)."""
    p = "p < 0.001" if a["p_value"] < 0.001 else f"p = {a['p_value']:.3f}"
    verdict = "**0과 구별됨**" if a["excludes_zero"] else "**0과 구별되지 않음**"
    return (f"{a['estimate'] * 100:+.2f}%p (95% 구간 {a['low'] * 100:+.2f} ~ {a['high'] * 100:+.2f}%p, {p}) — "
            + verdict)


def targeting_table(m):
    rnd = m["random"]
    rows = []
    for key, label in METHOD_LABELS.items():
        r = m["methods"][key]
        rows.append({"방법": label, "AUUC": f"{r['auuc']:.5f}", "Qini": f"{r['qini']:.5f}",
                     "무작위보다 좋을 우연 확률(p)": f"{r['p_value_qini']:.2f}"})
    rows.append({"방법": "무작위 선정 (95% 범위)",
                 "AUUC": f"{rnd['auuc']['low']:.5f} ~ {rnd['auuc']['high']:.5f}",
                 "Qini": f"{rnd['qini']['low']:.5f} ~ {rnd['qini']['high']:.5f}",
                 "무작위보다 좋을 우연 확률(p)": ""})
    st.dataframe(rows, hide_index=True, width="stretch")
    return [METHOD_LABELS[k] for k, r in m["methods"].items() if r["qini"] > rnd["qini"]["high"]]


def qini_chart(m, y_title):
    curve = pd.DataFrame(m["curve"])
    long = curve.melt(id_vars="fraction", var_name="방법", value_name="값")
    long["방법"] = long["방법"].map({**METHOD_LABELS, "random": "무작위"})
    st.altair_chart(
        alt.Chart(long).mark_line().encode(
            x=alt.X("fraction:Q", title="점수 높은 순으로 지원한 비율", axis=alt.Axis(format="%")),
            y=alt.Y("값:Q", title=y_title, axis=alt.Axis(format=".2%")),
            color=alt.Color("방법:N", legend=alt.Legend(orient="bottom", title=None)),
        ).properties(height=280),
        width="stretch",
    )


def orange_block():
    m = load_json("orange_metrics.json")
    st.markdown("#### Orange Belgium — 통신사 이탈 방지 캠페인 (이탈 데이터)")
    if not m:
        st.info("아직 결과가 없습니다. `python -m ml.eval_orange` 를 실행하면 여기에 표시됩니다.")
        return
    st.caption(f"{m['n']:,}명 · 변수 {m['n_features']}개 · 무작위 배정 · 통신사 데이터이며 포켓트윈과 무관합니다.")
    ate = m.get("average_effect")
    if ate:
        st.markdown(
            f"지원군 {ate['n_treated']:,}명 중 이탈 {ate['events_treated']}명 ({ate['rate_treated']:.2%}) · "
            f"대조군 {ate['n_control']:,}명 중 이탈 {ate['events_control']}명 ({ate['rate_control']:.2%}) · "
            f"지원 비율 {ate['treated_share']:.1%}"
        )
        st.markdown("**캠페인 평균 효과 (이탈률 변화)**  \n"
                    f"- 평균 차이: {ate_line(ate['difference_in_means'])}  \n"
                    f"- 이중 강건(AIPW): {ate_line(ate['aipw'])}")
    significant = targeting_table(m)
    if significant:
        st.success(f"{', '.join(significant)}의 Qini가 무작위 선정의 95% 범위를 넘었습니다.")
    else:
        st.warning("두 방법 모두 Qini가 무작위 선정의 95% 범위 안에 있습니다. "
                   "**이 데이터에서는 무작위보다 낫다고 말할 수 없습니다.**")
    if ate and not ate["aipw"]["excludes_zero"]:
        st.info("**Qini 결과를 읽는 법:** 캠페인의 평균 효과부터 0과 구별되지 않습니다. 평균적으로 효과가 보이지 않는 "
                "캠페인에서는 '누구에게 더 효과가 큰가'를 가려낼 신호도 거의 없으므로, Qini가 무작위와 같다는 것은 "
                "방법의 실패라기보다 **이 데이터로는 검증할 수 없다**는 뜻에 가깝습니다.")
    qini_chart(m, "Qini (전체 대비 막은 이탈)")
    st.caption("출처: Orange Belgium churn uplift (churn-uplift-mlg), Machine Learning Group (ULB), "
               "[OpenML 45580](https://www.openml.org/d/45580), CC BY-NC-ND. 데이터는 저장소에 포함하지 않습니다.")


def hillstrom_block():
    m = load_json("hillstrom_metrics.json")
    st.markdown("#### Hillstrom — 이메일 마케팅 실험 (이탈 데이터가 아님)")
    if not m:
        st.info("아직 결과가 없습니다. `python -m ml.eval_hillstrom` 을 실행하면 여기에 표시됩니다.")
        return
    st.caption(f"{m['n']:,}명 (여성 상품 이메일 대 이메일 없음) · 변수 {m['n_features']}개 · 무작위 배정 · "
               "결과는 2주 내 **사이트 방문**입니다. 이탈이 아니라 이메일 마케팅 반응이므로, "
               "'방법이 실제 무작위 실험에서 효과가 큰 사람을 고를 수 있는가'만 확인합니다.")
    for key, word in (("visit", "방문"), ("conversion", "구매")):
        a = m["average_effect"][key]
        st.markdown(
            f"**이메일의 평균 효과 ({word}률 변화)** 이메일 {a['n_treated']:,}명 중 {word} {a['events_treated']:,}명 "
            f"({a['rate_treated']:.2%}) · 없음 {a['n_control']:,}명 중 {a['events_control']:,}명 ({a['rate_control']:.2%})  \n"
            f"- 평균 차이: {ate_line(a['difference_in_means'])}  \n"
            f"- 이중 강건(AIPW): {ate_line(a['aipw'])}"
        )
    significant = targeting_table(m)
    if significant:
        st.success(f"{', '.join(significant)}의 Qini가 무작위 선정의 95% 범위를 넘었습니다 (방문 기준).")
    else:
        st.warning("두 방법 모두 Qini가 무작위 선정의 95% 범위 안에 있습니다 (방문 기준). "
                   "평균 효과가 분명한 실험에서도 **효과가 큰 사람을 무작위보다 잘 고른다고 말할 수 없습니다.**")
    qini_chart(m, "Qini (전체 대비 늘어난 방문)")
    st.caption("출처: Kevin Hillstrom, [MineThatData E-Mail Analytics And Data Mining Challenge (2008)]"
               "(https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html). "
               "명시된 라이선스는 없으며 저자가 분석용으로 공개한 데이터입니다. 실행할 때 내려받고 저장소에 포함하지 않습니다.")


def orange_tab():
    st.subheader("2단계: 실제 무작위 실험 데이터")
    st.caption("두 데이터 모두 포켓트윈과 무관합니다. Causal Forest·DR-Learner를 가상 데이터와 같은 설정으로 쓰고, "
               "5-fold 교차 적합 × 분할 시드 3개의 평균을 무작위 선정 1,000회와 비교합니다.")
    left, right = st.columns(2)
    with left:
        orange_block()
    with right:
        hillstrom_block()


def render():
    header("모델 성능", "점수는 파이프라인이 동작한다는 확인이며 실제 서비스의 정확도가 아닙니다")
    t1, t2, t3, t4 = st.tabs(["이탈 분류", "LSTM 조기 예측", "지원 효과 (가상 정답)", "실제 데이터 검증"])
    with t1:
        classifier_tab()
    with t2:
        lstm_tab()
    with t3:
        causal_tab()
    with t4:
        orange_tab()
