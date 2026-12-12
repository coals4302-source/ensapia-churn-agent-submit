"""묶음 승인: 사유·지원·이용 시기가 같은 이용자를 묶어 대표 메시지와 표본 3명으로 한 번에 검토한다."""
import pandas as pd
import streamlit as st

from churn_agent import agent, batching, llm, policy, risk_rules
from churn_agent.checks import BLOCKING, rule_check
from churn_agent.config import SUPPORT_LABELS
from views.common import FLOW_ASSUMPTION_NOTE, go, header
from views.style import status_tag

SCOPES = {"위험도 상위 200명": 200, "위험도 상위 400명": 400, "위험도 상위 800명": 800, "경고 이상 전체 (처음 한 번은 시간이 걸립니다)": None}
# 화면에 보이는 시간 환산은 직접 잰 값이 아니다. 담당자가 바꿔 볼 수 있는 가정이다.
ASSUMED_MINUTES = {"individual": 2.0, "grouped_item": 1.0}


@st.cache_data(show_spinner=False)
def _build(rules_version, limit, log_stamp):
    return batching.build(limit=limit)


def _log_stamp():
    log = agent.read_log()
    return len(log), (log[-1]["time"] if log else "")


def _counts_panel(c, scope):
    st.markdown(f"**{scope}** 가운데 현재 규칙에서 '경고' 이상이고 아직 결정이 없는 이용자를 묶었습니다.")
    with st.container(key="kpi_counts"):
        cols = st.columns(4)
    cols[0].metric("검토할 이용자", f"{c['people_to_review']:,}명")
    cols[1].metric("한 명씩 볼 때 확인 건수", f"{c['review_before']:,}건")
    cols[2].metric("묶어서 볼 때 확인 건수", f"{c['review_after']:,}건",
                   f"묶음 {c['groups']}개 · 개별 {c['solo_people']}명", delta_color="off", delta_arrow="off")
    cols[3].metric("위험 이용자", f"{c['targets']:,}명", f"묶음에 담김 {c['grouped_people']:,}명",
                   delta_color="off", delta_arrow="off")
    st.markdown(
        f"**묶음에서 제외** · 문의 먼저 답변 {c['excluded_inquiry']:,}명 · 근거 약함 {c['excluded_weak']:,}명 · "
        f"위기 {c['excluded_crisis']:,}명 · 아동 안전 {c['excluded_child_safety']:,}명 · "
        f"이미 처리 {c['already_handled']:,}명"
    )
    if c["already_handled"]:
        st.caption(f"이미 승인·반려·보류 등으로 처리한 {c['already_handled']:,}명은 묶음에 다시 담지 않습니다. "
                   "다시 결정하려면 '에이전트 실행'에서 해당 이용자를 골라 주세요.")
    st.caption("확인 건수 = 묶음마다 대표 메시지 1 + 표본 3명 + 예외 이용자, 표본에서 예외가 나온 묶음은 구성원 전체, "
               "묶이지 않은 이용자(문의 먼저 답변·근거 약함 포함) 한 명당 1. 위기·아동 안전 이용자는 두 숫자 모두에서 빠집니다. "
               "위 숫자는 이 데모의 가상 데이터에서 센 값입니다.")
    with st.expander("시간으로 바꿔 보기 (가정)"):
        a = st.number_input("한 명씩 검토할 때 1건당 분 (가정)", 0.5, 10.0, ASSUMED_MINUTES["individual"], 0.5)
        b = st.number_input("묶음의 항목 1건당 분 (가정)", 0.5, 10.0, ASSUMED_MINUTES["grouped_item"], 0.5)
        st.write(f"{c['review_before'] * a:,.0f}분 → {c['review_after'] * b:,.0f}분")
        st.caption("가정입니다. 실제로 재지 않았고, 묶음 항목 하나는 대표 메시지·표본·예외마다 걸리는 시간이 다릅니다.")


def _evidence(m):
    st.markdown(f"**{m['user_id']}** · {m['grade']} · 위험도 {m['risk']:.0%} · 추정 효과 {m['effect'] * 100:.1f}%p")
    st.caption(f"사유 근거: {m['basis']} · 근거 확신도: {m['level']}")
    st.caption(f"1차 탐지 기준(가설) {risk_rules.RULES[risk_rules.DETECTION]['short']}: "
               f"{'해당' if m['detected'] else '해당 안 됨'} · 원인 태그(가설): {' · '.join(m['tags']) or '없음'}")
    if m["shap"]:
        st.write("위험 요인: " + " · ".join(m["shap"]))
    for q in m["quotes"]:
        st.write(f"“{q}” _(시연용 가상 글)_")
    if m.get("experiment"):
        st.caption(f":material/science: 이 이용자에게는 톰슨 샘플링의 실험 후보({SUPPORT_LABELS[m['experiment']]})도 있습니다. "
                   "묶음 승인에는 포함되지 않으며, 에이전트 실행 화면에서 따로 고를 수 있습니다.")
    if m["flags"]:
        st.warning("예외: " + ", ".join(batching.FLAG_LABELS[f] for f in m["flags"])
                   + (f" ({', '.join(m['issues'])})" if m["issues"] else ""))


def _group_view(g, key):
    tpl = g["template"]
    st.subheader(g["title"])
    st.caption(f"기본 추천 기준 · {len(g['members'])}명 · 예외 {len(g['exceptions'])}명 · 묶음 번호 {g['id']}")
    if g["gacha_stopped"]:
        st.caption(f"원인 태그 '{risk_rules.RULES[risk_rules.TAG_GACHA]['short']}' (가설)가 있는 이용자만 묶었습니다. "
                   "문구에서 뽑기나 해피 사용을 권하지 않습니다.")
    if g["reason"] == "운영 불만":
        st.warning("운영 불만은 아이템 지원으로 풀기 어렵습니다. 문의 답변을 먼저 처리했는지 확인하세요.")

    st.markdown("##### ① 대표 메시지")
    st.caption(f"{status_tag('예시')} **미리 저장한 예시 문구** (묶음 화면은 실시간 AI 작성을 하지 않습니다)",
               unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(f"**{tpl['title']}**")
        st.write(tpl["body"])
    base_issues = rule_check(f"{tpl['title']}\n{tpl['body']}")
    if base_issues:
        for i in base_issues:
            st.warning(f"**{i['category']}** — “{i['quote']}”  \n{i['advice']}")
    else:
        st.success("규칙 검수에서 걸린 항목이 없습니다.")

    st.markdown(f"##### ② 무작위 표본 {len(g['sample'])}명")
    st.caption("묶음 번호와 운영 규칙 버전으로 정해진 표본이라 다시 뽑아 고를 수 없습니다.")
    for m in g["sample"]:
        with st.container(border=True):
            _evidence(m)

    st.markdown("##### ③ 예외 이용자 (묶음 승인에서 제외, 개별 검토)")
    if g["exceptions"]:
        st.dataframe(
            pd.DataFrame([{"이용자": m["user_id"], "위험도": f"{m['risk']:.0%}",
                           "예외": ", ".join(batching.FLAG_LABELS[f] for f in m["flags"]),
                           "표본": "예" if m in g["sample"] else ""} for m in g["exceptions"]]),
            hide_index=True, width="stretch")
        who = st.selectbox("개별로 보러 가기", [m["user_id"] for m in g["exceptions"]], key=f"{key}_who")
        if st.button("에이전트 실행 화면에서 보기", key=f"{key}_go"):
            go("agent", who)
    else:
        st.write("없음")

    st.markdown("##### ④ 결정")
    if g["full_review"]:
        with st.container(key=f"weak_full_{key}"):
            st.error(f"표본에 예외가 있어({', '.join(g['full_review_users'])}) **이 묶음 전체를 다시 검토해야 합니다.** "
                     "묶음 승인은 열리지 않습니다. 구성원을 개별로 확인해 주세요.", icon=":material/block:")
            who = st.selectbox("구성원 보기", [m["user_id"] for m in g["members"]], key=f"{key}_all")
            if st.button("에이전트 실행 화면에서 보기", key=f"{key}_goall"):
                go("agent", who)
        return

    with st.container(border=True, key=f"review_decision_{key}"):
        n = len(g["eligible"])
        title = st.text_input("제목", tpl["title"], key=f"{key}_title")
        body = st.text_area("본문 (고치면 '수정 후 승인'으로 기록됩니다)", tpl["body"], height=110, key=f"{key}_body")
        edited = title.strip() != tpl["title"] or body.strip() != tpl["body"]
        issues = rule_check(f"{title}\n{body}") if edited else base_issues
        override = True
        if issues:
            if edited:
                for i in issues:
                    st.warning(f"**{i['category']}** — “{i['quote']}”  \n{i['advice']}")
            if any(i["category"] == BLOCKING for i in issues):
                st.error("**아동 안전**에 걸린 문구는 그대로 승인할 수 없습니다. 본문을 고치거나 반려해 주세요.")
                override = False
            else:
                override = st.checkbox("검수에서 걸린 부분을 확인했고, 그대로 승인합니다", key=f"{key}_override")
        st.caption(f"승인하면 예외를 뺀 {n}명 각각에게 개별 승인과 같은 결정 기록이 남습니다. 실제 발송은 하지 않습니다.")
        if st.button(f"✅ {n}명 수정 후 승인" if edited else f"✅ {n}명 승인", type="primary", key=f"{key}_ok",
                     disabled=not override or not title.strip() or not body.strip() or n == 0):
            decision = "수정 후 승인" if edited else "승인"
            batching.decide(g, decision, title, body)
            st.session_state["batch_done"] = f"{g['title']}: {n}명 {decision} 기록"
            st.rerun()
        with st.expander("묶음 전체 반려"):
            reason = st.radio("반려 사유", agent.REJECT_REASONS, key=f"{key}_reason")
            note = st.text_input("자세한 사유 (선택)", key=f"{key}_note")
            if st.button(f"{n}명 반려", key=f"{key}_no", disabled=n == 0):
                batching.decide(g, "반려", tpl["title"], tpl["body"], reason, note)
                st.session_state["batch_done"] = f"{g['title']}: {n}명 반려 기록 (사유: {reason})"
                st.rerun()


def _individual_list(key, title, rows, note, why=None):
    """묶지 않은 이용자 목록과 개별 검토로 가는 버튼."""
    with st.expander(f"{title} {len(rows):,}명 (개별 검토)"):
        st.caption(note)
        table = []
        for r in rows:
            row = {"이용자": r["user_id"], "사유": r["reason"], "위험도": f"{r['risk']:.0%}",
                   "1차 탐지 (가설)": risk_rules.RULES[risk_rules.DETECTION]["short"] if r["detected"] else "-",
                   "원인 태그 (가설)": " · ".join(r["tags"]) or "-"}
            if why:
                row["묶지 않은 이유"] = r[why]
            table.append(row)
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        who = st.selectbox("개별로 보러 가기", [r["user_id"] for r in rows], key=f"{key}_who")
        if st.button("에이전트 실행 화면에서 보기", key=f"{key}_go"):
            go("agent", who)


def render():
    header("묶음 승인", "사유·지원·이용 시기가 같은 이용자를 묶어 검토")
    st.caption(FLOW_ASSUMPTION_NOTE)
    if not llm.is_live():
        st.info("API 키가 없어 메시지는 **미리 저장한 예시**입니다. 묶음 만들기와 규칙 검수는 그대로 동작합니다.")
    st.caption("위기 의심 이용자, 아동 안전 표시가 있는 이용자, '문의 후 이탈 조짐' 태그가 있는 이용자, "
               "근거 약함(효과 95% 구간이 0 포함) 이용자는 묶지 않습니다.")
    if done := st.session_state.pop("batch_done", None):
        st.success(done)

    scope = st.selectbox("대상 범위", list(SCOPES), index=0)
    rules = policy.load()
    with st.spinner("묶는 중… (처음 한 번만 걸립니다)"):
        result = _build(rules["version"], SCOPES[scope], _log_stamp())
    _counts_panel(result["counts"], scope)

    groups = result["groups"]
    if not groups:
        st.info("묶을 수 있는 이용자가 없습니다.")
    else:
        names = {g["id"]: f"{g['title']} — {len(g['members'])}명"
                 + (" · 전체 재검토" if g["full_review"] else f" · 예외 {len(g['exceptions'])}")
                 for g in groups}
        chosen = st.selectbox("묶음 선택", list(names), format_func=names.get)
        _group_view(next(g for g in groups if g["id"] == chosen), f"batch_{chosen}")

    if result["inquiry"]:
        _individual_list("inquiry", "문의 먼저 답변이 필요한 이용자", result["inquiry"],
                         "원인 태그 '문의 후 이탈 조짐' (가설). 문의에 답하기 전에는 지원 문구를 승인하지 않습니다.")
    if result["weak"]:
        _individual_list("weak", "근거 약함 이용자", result["weak"],
                         "Causal Forest 95% 구간이 0을 포함합니다. 개별 화면에서 실험 후보나 보류군을 고릅니다.")
    if result["solo"]:
        _individual_list("solo", "그 밖에 묶이지 않은 이용자", result["solo"],
                         "사유가 뚜렷하지 않거나 묶음이 작은 경우입니다.", why="why_solo")
