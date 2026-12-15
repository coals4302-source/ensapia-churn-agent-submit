"""되돌아보기: 14일 결과 → AI 토론 → 수정안 → 담당자 승인 → 바로 대응에 반영."""
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from churn_agent import arena, gemini, memory, policy
from churn_agent.agent import KST, compare_rules, read_log, run_next_cycle
from churn_agent.config import DEBATE_COOLDOWN_SECONDS, SUPPORT_LABELS, SUPPORTS
from views.common import FLOW_ASSUMPTION_NOTE, header
from views.style import status_tag

AVATARS = {"advocate": ":material/record_voice_over:", "analyst": ":material/analytics:", "manager": ":material/work:"}
SIMULATED = "**14일 뒤 결과는 가상으로 만든 값입니다.** 메시지는 실제로 보내지 않았습니다."


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def points(x):
    return "-" if x is None else f"{x * 100:+.1f}%p"


def result_section(cycle):
    st.subheader(f"① {cycle}주기, 14일 뒤 결과")
    st.warning(SIMULATED, icon=":material/science:")
    s = memory.cycle_summary(cycle)
    o = s["overall"]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"지원군 복귀율 ({o['n_treated']}명)", pct(o["rate_treated"]))
    c2.metric(f"보류군 복귀율 ({o['n_holdout']}명)", pct(o["rate_holdout"]))
    c3.metric("차이", points(o["diff"]))
    st.caption("복귀율은 지원 14일 뒤 재접속한 이용자의 비율입니다. 보류군도 같은 시점의 재접속 여부를 기록합니다.")
    st.caption(f"95% 신뢰구간 {points(o['low'])} ~ {points(o['high'])} · "
               "추천 대상의 약 25%는 무작위로 지원하지 않고 비교했습니다.")
    rows = []
    for name in SUPPORTS:
        r = s["by_support"][name]
        sure = r["low"] is not None and r["low"] > 0
        rows.append({"지원": SUPPORT_LABELS[name], "지원/보류 인원": f"{r['n_treated']} / {r['n_holdout']}",
                     "복귀율 차이": points(r["diff"]), "95% 구간": f"{points(r['low'])} ~ {points(r['high'])}",
                     "판단": "차이 있음" if sure else "불확실"})
    st.dataframe(rows, hide_index=True, width="stretch")


def debate_section(debate):
    if debate["source"] == "example":
        st.caption(f"{status_tag('예시')} **미리 저장한 예시 토론** (실시간 AI 토론이 아닙니다. "
                   "써 둔 문장에 이번 주기의 수치를 채웠고, 표는 정해진 규칙으로 매깁니다.)"
                   + (f" · {debate['note']}" if debate.get("note") else ""), unsafe_allow_html=True)
    else:
        st.caption(":material/smart_toy: AI 세 역할의 실시간 토론 (입력은 가상 데이터를 집계한 수치뿐)")
    for title, key in [("1라운드 · 의견", "opinions"), ("2라운드 · 반박", "rebuttals")]:
        st.markdown(f"**{title}**")
        for role, text in debate[key].items():
            with st.chat_message(arena.ROLES[role][0], avatar=AVATARS[role]):
                st.markdown(f"**{arena.ROLES[role][0]}**  \n{text}")
    st.markdown("**3라운드 · 투표**")
    rows = []
    for p in debate["proposals"]:
        for role, v in debate["votes"][p["id"]].items():
            rows.append({"수정안": p["kind"], "참가자": arena.ROLES[role][0], "표": v["vote"], "이유": v["reason"]})
    st.dataframe(rows, hide_index=True, width="stretch")


def approval_section(debate, rules):
    st.subheader("③ 수정안 — 담당자가 승인해야 바로 대응에 반영됩니다")
    chosen = []
    for p in debate["proposals"]:
        r = debate["results"][p["id"]]
        count = r["count"]
        with st.container(border=True):
            verdict = ":material/check_circle: AI 토론 채택" if r["adopted"] else ":material/cancel: AI 토론 기각"
            st.markdown(f"**[{p['kind']}] {p['title']}**  \n{verdict} · 찬성 {count['찬성']} / "
                        f"반대 {count['반대']} / 보류 {count['보류']}")
            for line in r["dissent"]:
                st.markdown(f"> 소수 의견 — {line}")
            if r["adopted"] and st.checkbox("이 수정안을 승인", key=f"approve_{debate['cycle']}_{p['id']}"):
                chosen.append(p)
    note = st.text_input("담당자 메모 (회고록에 남깁니다)", key=f"retro_note_{debate['cycle']}")
    label = f"승인한 {len(chosen)}건을 바로 대응에 반영" if chosen else "아무것도 바꾸지 않고 회고록만 저장"
    if st.button(label, type="primary"):
        after = policy.apply_changes(rules, [p["change"] for p in chosen]) if chosen else rules
        memory.save_retro({
            "time": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
            "cycle": debate["cycle"],
            "approved": [p["title"] for p in chosen],
            "from_version": rules["version"],
            "to_version": after["version"],
            "note": note,
            "debate": debate,
        })
        st.session_state.pop("debate", None)
        st.rerun()


def comparison_section(rules):
    before = policy.previous(rules)
    if not before:
        return
    st.subheader(f"④ 반영 전후: 무엇이 달라졌나 (v{before['version']} → v{rules['version']})")
    st.caption("기본 추천은 항상 추정 효과가 가장 큰 지원이라 회고로 바뀌지 않습니다. 바뀌는 것은 "
               "**실험 후보를 뽑는 톰슨 선택 확률**, 등급 기준, 메시지 말투입니다.")
    with st.spinner("같은 이용자에게 두 규칙을 적용하는 중…"):
        result = compare_rules(before, rules)
    table = result["table"]
    changed = table[table.support_before != table.support_after]
    tone_note = f"이전: {before['tone']}" if before["tone"] != rules["tone"] else "변화 없음"
    delta = result["targets_after"] - result["targets_before"]
    st.markdown("\n".join([
        f"- **'경고' 이상 대상** {result['targets_after']:,}명 ({delta:+,}명)",
        f"- **톰슨 선택 확률 1위가 바뀐 이용자** {len(changed)} / {len(table)}명",
        f"- **메시지 기본 말투** {rules['tone']} ({tone_note})",
    ]))

    share = pd.DataFrame({
        f"v{before['version']} (반영 전)": table.support_before.map(SUPPORT_LABELS).value_counts(),
        f"v{rules['version']} (반영 후)": table.support_after.map(SUPPORT_LABELS).value_counts(),
    }).fillna(0).astype(int)
    st.markdown("**실험 후보 구성 변화** (표본 이용자별 톰슨 선택 확률 1위 지원의 인원 수)")
    st.dataframe(share, width="stretch")

    moved = table[(table.support_before != table.support_after) | (table.grade_before != table.grade_after)]
    if len(moved):
        st.markdown("**달라진 이용자 예시**")
        view = pd.DataFrame({
            "이용자": moved.user_id,
            "사유 집단": moved.segment,
            "등급 (전 → 후)": moved.grade_before + " → " + moved.grade_after,
            "톰슨 1위 (전)": moved.support_before.map(SUPPORT_LABELS) + moved.prob_before.map(" · 선택 확률 {:.0%}".format),
            "톰슨 1위 (후)": moved.support_after.map(SUPPORT_LABELS) + moved.prob_after.map(" · 선택 확률 {:.0%}".format),
        })
        st.dataframe(view.head(15), hide_index=True, width="stretch")
        st.caption("'선택 확률'은 톰슨 샘플링에서 그 지원이 뽑힐 확률이며, 이탈 위험이나 지원 효과가 아닙니다. "
                   "'에이전트 실행'에서 같은 이용자를 열면 확인할 수 있습니다.")
    else:
        st.write("표본에서는 추천이 달라진 이용자가 없습니다.")


def review_tab():
    rules = policy.load()
    cycle = memory.latest_cycle()
    done = {r["cycle"]: r for r in memory.retros()}
    result_section(cycle)

    st.subheader("② AI 토론")
    st.caption(" · ".join(f"{AVATARS[k]} {name}: {job}" for k, (name, job) in arena.ROLES.items()))
    if cycle in done:
        st.success(f"{cycle}주기 회고를 마쳤습니다. 반영한 수정안 {len(done[cycle]['approved'])}건.")
        with st.expander("이 회고의 토론 다시 보기"):
            debate_section(done[cycle]["debate"])
        comparison_section(rules)
        st.divider()
        if st.button("⏩ 다음 14일이 지난 것으로 치고 결과 만들기 (가상)", type="primary"):
            with st.spinner("지금 규칙으로 추천하고 결과를 만드는 중…"):
                run_next_cycle()
            st.rerun()
        return

    debate = st.session_state.get("debate")
    if not debate or debate["cycle"] != cycle:
        wait = DEBATE_COOLDOWN_SECONDS - (time.time() - st.session_state.get("debate_last_start", 0))
        if st.button("🏟️ AI 토론 시작", type="primary"):
            if wait > 0:
                st.info(f"방금 토론을 시작했습니다. {int(wait) + 1}초 뒤에 다시 시작할 수 있습니다.")
            else:
                st.session_state["debate_last_start"] = time.time()
                with st.spinner("세 역할이 토론 중…"):
                    st.session_state["debate"] = arena.run(cycle, rules, read_log())
                st.rerun()
        st.caption("AI에게는 가상 데이터를 집계한 수치만 보내며, "
                   "API 키가 없으면 저장된 예시 토론을 보여줍니다. 수정안은 담당자가 승인해야 반영됩니다.")
        comparison_section(rules)
        return
    debate_section(debate)
    approval_section(debate, rules)


def memory_tab():
    rules = policy.load()
    st.markdown("**지금 바로 대응이 따르는 운영 규칙**")
    g = rules["grades"]
    st.write(f"v{rules['version']} · 등급 기준 주의 {g['주의']:.0%} / 경고 {g['경고']:.0%} / 심각 {g['심각']:.0%} · "
             f"메시지 말투 '{rules['tone']}' · 지원 선택에 반영한 주기: {rules['memory_cycles'] or '없음 (인과 모델 추정만)'}")

    st.markdown("**누적 결과** (가상 시뮬레이션)")
    rows = []
    for c in sorted(memory.outcomes().cycle.unique()):
        s = memory.cycle_summary(c)
        o = s["overall"]
        rows.append({"주기": int(c), "인원": s["n"], "지원군 복귀율": pct(o["rate_treated"]),
                     "보류군 복귀율": pct(o["rate_holdout"]), "차이": points(o["diff"])})
    st.dataframe(rows, hide_index=True, width="stretch")

    log = read_log()
    st.markdown(f"**담당자 결정** {len(log)}건 — 자세한 내용은 '처리 기록' 화면")

    st.markdown("**회고록**")
    retros = memory.retros()
    if not retros:
        st.write("아직 회고록이 없습니다.")
    for r in reversed(retros):
        with st.expander(f"{r['cycle']}주기 회고 · {r['time']} · v{r['from_version']} → v{r['to_version']}"):
            st.write("반영: " + (", ".join(r["approved"]) or "없음"))
            if r["note"]:
                st.write(f"담당자 메모: {r['note']}")
            for p in r["debate"]["proposals"]:
                res = r["debate"]["results"][p["id"]]
                st.write(f"- {p['title']} — AI 토론 {'채택' if res['adopted'] else '기각'}")
                for line in res["dissent"]:
                    st.write(f"  - 소수 의견: {line}")

    with st.expander("시연 초기화"):
        st.write("운영 규칙, 앱에서 만든 주기, 회고록을 처음 상태로 되돌립니다. 담당자 결정 기록은 남습니다.")
        if st.button("처음 상태로 되돌리기"):
            policy.reset()
            memory.reset()
            st.session_state.pop("debate", None)
            st.session_state.pop("run", None)
            st.rerun()


def render():
    header("AI 토론", "지원이 효과가 있었는지 되돌아보고 다음 판단을 바꿉니다")
    st.caption(FLOW_ASSUMPTION_NOTE)
    if not gemini.is_live():
        st.info("API 키가 없어 AI 토론은 **미리 저장한 예시**를 사용합니다. 결과 집계, 투표 집계, 규칙 반영은 실제로 동작합니다.")
    t1, t2 = st.tabs(["회고 진행", "장기 기억"])
    with t1:
        review_tab()
    with t2:
        memory_tab()
