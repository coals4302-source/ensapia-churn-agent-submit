"""에이전트 실행: 분석 → 지원 추천 → 메시지 초안 → 검수 → 담당자 승인·수정·반려."""
import streamlit as st

from churn_agent import evidence, llm, policy, risk_rules, rewards
from churn_agent.agent import (
    DECISION_HOLDOUT,
    DECISION_INQUIRY,
    EVIDENCE_WEAK,
    KIND_DEFAULT,
    KIND_EXPERIMENT,
    KIND_INQUIRY,
    METHOD_LABELS,
    MIN_EFFECT,
    REJECT_REASONS,
    analyze_user,
    default_method,
    evidence_for,
    eligible_supports,
    excluded_supports,
    feedback_for,
    final_decision,
    inquiry_confirmed,
    inquiry_wait_days,
    kind_of,
    read_log,
    recommend,
    top_choice,
    user_history,
    what_if,
    write_log,
)
from churn_agent.checks import BLOCKING, rule_check
from churn_agent.config import SUPPORT_LABELS, SUPPORTS
from churn_agent.data import load_artifact
from views.common import FLOW_ASSUMPTION_NOTE, grade_badge, go, header, pick_user
from views.style import evidence_tag, stepper, status_tag
from views.widgets import analysis_result


def start_run(user_id, support=None, redo=False):
    """분석부터 검수까지 이어서 실행하고 결과를 세션에 담는다. redo: 담당자가 다시 결정하겠다고 이미 고른 경우."""
    run_id = st.session_state.get("run_seq", 0) + 1
    st.session_state["run_seq"] = run_id
    rules = policy.load()
    run = {"id": run_id, "user_id": user_id, "decision": None, "rules_version": rules["version"],
           "redo": redo}

    with st.status("에이전트 실행 중…", expanded=True) as status:
        st.write("① 행동 로그에서 위험 신호 확인")
        st.write("② 문의 글과 SHAP 요인으로 원인 분석")
        info = analyze_user(user_id)
        run["info"] = info
        tags = risk_rules.flags_of(user_id)
        run["tags"] = tags
        if info["crisis"]:
            status.update(label="위기 신호 발견 — 담당자에게 바로 전달", state="error")
        else:
            st.write("③ 지원별 효과를 추정해 추천")
            method = default_method()
            excluded = excluded_supports(user_id)
            rejected = sum(1 for e in user_history(user_id) if e["decision"] == "반려")
            rec = recommend(user_id, method, excluded, salt=rejected)
            run.update(method=method, excluded=excluded, rec=rec)
            # 기본값은 항상 추정 효과가 가장 큰 지원. 실험 후보는 담당자가 골라야 쓰인다.
            # 단, 기본 추천의 근거가 약하면(효과 구간이 0 포함) 확정으로 내지 않고 담당자가 실험·보류를 고르게 한다.
            chosen = support or (rec["default"][0] if rec["default"] and not rec["weak"] else None)
            # '문의 후 이탈 조짐' 태그: 담당자가 답변을 확인하기 전에는 지원 안내를 만들지 않는다.
            run["inquiry_first"] = risk_rules.TAG_INQUIRY in tags and not inquiry_confirmed(user_id)
            if run["inquiry_first"]:
                chosen = None
                st.write("④ 문의 답변 초안 작성")
                run["wait_days"] = inquiry_wait_days(user_id)
                draft = dict(llm.inquiry_reply_for(run["wait_days"]))
                run.update(draft=draft, feedback=[])
                check(run, inquiry_reply=True)
            run["support"] = chosen
            if chosen:
                st.write("④ 안내 메시지 초안 작성")
                feedback = feedback_for(user_id)
                draft = llm.draft_message(chosen, info["main_reason"], feedback, variant=rejected,
                                          tone=rules["tone"], gacha_stopped=risk_rules.TAG_GACHA in tags)
                run.update(draft=draft, feedback=feedback)
                check(run)
            status.update(label="분석 완료 — 담당자의 결정을 기다립니다", state="complete", expanded=False)
    st.session_state["run"] = run


def check(run, inquiry_reply=False):
    draft = run["draft"]
    st.write("⑤ 문구 검수")
    ai_issues, check_note = llm.review_message(draft["title"], draft["body"], inquiry_reply=inquiry_reply)
    run.update(
        issues=rule_check(f"{draft['title']}\n{draft['body']}") + (ai_issues or []),
        check_note=check_note,
        ai_checked=ai_issues is not None,
    )


def show_issues(issues):
    for i in issues:
        st.warning(f"**{i['category']}** ({i['by']} 검수) — “{i['quote']}”  \n{i['advice']}")


def crisis_step(run):
    user_id = run["user_id"]
    st.subheader("② 원인 분석")
    for q in run["info"]["crisis"]:
        with st.container(border=True):
            st.caption(f"{q['source']} · {q['date']} (시연용으로 만든 글이며 실제 이용자의 글이 아닙니다)")
            st.write(f"“{q['text']}”")
            analysis_result(q["analysis"])
    st.info("에이전트는 여기서 멈춥니다. 지원 추천과 자동 메시지를 만들지 않습니다.")
    note = st.text_input("담당자 메모 (선택)", key=f"crisis_note_{run['id']}")
    if run["decision"]:
        st.success("확인 기록을 남겼습니다.")
    elif st.button("직접 확인하고 대응하겠습니다", type="primary"):
        write_log(user_id, "위기 확인", note=note)
        run["decision"] = "위기 확인"
        st.rerun()


def analysis_step(run, user):
    st.subheader("① 감지")
    lstm = load_artifact("lstm_weekly_risk.csv").set_index("user_id").loc[run["user_id"]]
    st.markdown(
        f"{grade_badge(user.grade)} 위험도 **{user.risk:.0%}** · "
        f"LSTM 주차별 위험도: 4주차 {lstm['week4']:.0%} → 6주차 {lstm['week6']:.0%} → 8주차 {lstm['week8']:.0%}",
        unsafe_allow_html=True,
    )
    row = risk_rules.table().loc[run["user_id"]]
    detected = risk_rules.DETECTION in run.get("tags", risk_rules.flags_of(run["user_id"]))
    rule = risk_rules.RULES[risk_rules.DETECTION]
    st.markdown(f"1차 탐지 기준(가설) **{rule['short']}**: {'🔴 해당' if detected else '⚪ 해당 안 됨'} "
                f"({risk_rules.values_text(risk_rules.DETECTION, row)})")
    tags = [risk_rules.RULES[t]["short"] for t in risk_rules.TAGS if row[t]]
    st.markdown("원인 태그(가설): " + (" · ".join(f"🏷️ **{t}**" for t in tags) if tags else "없음"))
    level = evidence.level_of(run["user_id"], read_log())
    st.markdown(f"근거 확신도: **{evidence.label(level)}** — {evidence.LEVELS[level]}")
    st.caption("자동 점수는 확인 순서를 정할 뿐 확정하지 않습니다. 확정은 담당자가 합니다.")


def cause_step(run):
    info = run["info"]
    st.subheader("② 원인 분석")
    st.markdown(f"추정 사유: **{info['main_reason']}** (근거: {info['reason_basis']})")
    for r in info["shap"]:
        st.markdown(f"- {r['label']} **{r['value']}** → 위험 높임")
    if info["log_reasons"]:
        st.caption("행동 로그가 가리키는 사유: " + ", ".join(info["log_reasons"]))
    for q in info["inquiries"]:
        with st.container(border=True):
            st.caption(f"{q['source']} · {q['date']}")
            st.write(f"“{q['text']}”")
            analysis_result(q["analysis"])


def exclude(run, support):
    write_log(run["user_id"], "제외", support, kind=kind_of(support, run["rec"]),
              evidence=evidence_for(run["user_id"], support))
    start_run(run["user_id"])


def evidence_line(evidence):
    if not evidence:
        return
    if evidence["level"] == EVIDENCE_WEAK:
        st.markdown(f"{evidence_tag('근거 약함')} {evidence['reason']}", unsafe_allow_html=True)
    else:
        st.markdown(f"{evidence_tag('근거 충분')} {evidence['reason']}", unsafe_allow_html=True)


def redo_gate(run):
    """이미 승인·반려·보류한 이용자면 경고하고, 다시 결정하겠다고 체크해야 결정 버튼이 열린다."""
    prior = final_decision(run["user_id"])
    if not prior or run["redo"]:
        return True
    label = f" · {prior['support_label']}" if prior.get("support_label") else ""
    st.warning(f"이미 처리한 이용자입니다: **{prior['decision']}**{label} ({prior['time']}). "
               "다시 결정하면 처리 기록이 한 건 더 쌓입니다.")
    return st.checkbox("이미 처리한 것을 확인했고, 다시 결정합니다", key=f"redo_{run['id']}")


def candidate_card(run, user, kind, pick):
    """기본 추천 또는 실험 후보 한 장: 추천 이유, 예상 효과, 실험 여부, 선택·제외."""
    rec, info = run["rec"], run["info"]
    support, effect = pick
    after, after_grade = what_if(user.risk, effect)
    experiment = kind == KIND_EXPERIMENT
    evidence = evidence_for(run["user_id"], support)
    weak_default = not experiment and rec["weak"]
    with st.container(border=True, key=f"{'weak' if weak_default else 'review'}_{'exp' if experiment else 'def'}_{run['id']}"):
        st.markdown(f"#### {':material/science: ' if experiment else ''}{kind}"
                    + (f" {evidence_tag('근거 약함')}" if weak_default else ""), unsafe_allow_html=True)
        st.markdown(f"**{SUPPORT_LABELS[support]}**")
        if experiment:
            reason = (
                "톰슨 샘플링이 이번에 시험해 보자고 뽑은 지원입니다. 기본 추천보다 추정 효과는 작지만, "
                "아직 불확실한 지원의 결과를 모으기 위한 후보입니다. "
                f"**톰슨 선택 확률 {rec['probs'][support]:.0%}** (뽑힐 확률이며, 위험도나 효과가 아닙니다)"
            )
        else:
            factors = ", ".join(r["label"] for r in info["shap"][:2]) or "뚜렷한 요인 없음"
            reason = (
                f"{METHOD_LABELS[run['method']]}가 추정한 효과가 가장 큰 지원입니다. "
                f"추정 사유는 '{info['main_reason']}', 주요 위험 요인은 {factors}입니다."
            )
        st.markdown(f"**추천 이유** {reason}")
        st.markdown(
            f"**예상 효과** 이탈 확률 {effect * 100:.1f}%p 감소 추정 · 위험도 {user.risk:.0%} → {after:.0%} "
            f"({grade_badge(user.grade)} → {grade_badge(after_grade)})",
            unsafe_allow_html=True,
        )
        evidence_line(evidence)
        if risk_rules.TAG_GACHA in run["tags"]:
            row = risk_rules.table().loc[run["user_id"]]
            st.markdown(
                f"**함께 본 근거** 원인 태그 '{risk_rules.RULES[risk_rules.TAG_GACHA]['short']}' (가설): "
                f"{risk_rules.values_text(risk_rules.TAG_GACHA, row)}. 추정 효과는 바꾸지 않았고, "
                "문구에서 뽑기나 해피 사용을 권하지 않습니다."
            )
        if experiment:
            st.markdown("**실험 여부** 실험입니다. 효과를 확인하려는 선택입니다.")
        elif weak_default:
            st.markdown("**실험 여부** 근거가 약해 확정 추천으로 내지 않습니다. 쓰려면 실험으로 기록됩니다.")
        else:
            st.markdown("**실험 여부** 실험이 아닙니다. 기본으로 선택됩니다.")
        if run["decision"]:
            return
        c1, c2 = st.columns(2)
        selected = run["support"] == support
        label = f"{kind}로 초안 작성" if not weak_default else "실험으로 알고 기본 추천 초안 작성"
        if c1.button("선택됨 (아래에서 승인)" if selected else label,
                     key=f"use_{kind}_{run['id']}", disabled=selected, width="stretch"):
            start_run(run["user_id"], support=support)
            st.rerun()
        if c2.button(f"{kind} 제외", key=f"exclude_{kind}_{run['id']}", width="stretch"):
            exclude(run, support)
            st.rerun()


def inquiry_step(run):
    """문의 먼저 답변: 답변 초안 → 검수 → 담당자 확인. 추천 지원은 그다음 순서다."""
    rec = run["rec"]
    st.subheader("③ 문의 먼저 답변")
    follow = (f"**{SUPPORT_LABELS[rec['default'][0]]}** (추정 이탈 감소 {rec['default'][1] * 100:.1f}%p)"
              if rec["default"] else "추천할 지원 없음")
    st.warning(
        f"원인 태그 '{risk_rules.RULES[risk_rules.TAG_INQUIRY]['short']}' (가설)  \n"
        "**1. 지금 할 일: 문의 먼저 답변** (문의 확인·해결 안내)  \n"
        f"답변 대기일 **{run.get('wait_days', 0):.0f}일**"
        + (" (오래 기다려 사과 문구가 들어간 기본 답변 초안을 준비했습니다)  \n"
           if run.get("wait_days", 0) >= rewards.LATE_REPLY_DAYS else "  \n")
        + "기본 답변 초안을 확인하고 승인만 하면 바로 답변합니다. 이것은 보상이 아니라 **대응**입니다.  \n"
        f"2. 답변을 확인한 뒤 후속 지원: {follow}"
    )
    message_steps(run)

    st.subheader("⑥ 담당자 확인")
    draft = run["draft"]
    title = st.text_input("제목", draft["title"], key=f"title_{run['id']}")
    body = st.text_area("본문", draft["body"], height=120, key=f"body_{run['id']}")
    edited = title.strip() != draft["title"] or body.strip() != draft["body"]
    override = approval_gate(run, title, body, edited)
    if st.button("✅ 문의 답변 확인 (후속 지원 보기)", type="primary",
                 disabled=not override or not title.strip() or not body.strip()):
        write_log(run["user_id"], DECISION_INQUIRY, title=title.strip(), body=body.strip(),
                  source=draft["source"], kind=KIND_INQUIRY)
        start_run(run["user_id"])
        st.rerun()


def recommend_step(run, user):
    follow_up = risk_rules.TAG_INQUIRY in run["tags"]
    st.subheader("③ 후속 지원 추천" if follow_up else "③ 지원 추천")
    if follow_up:
        st.success("문의 답변 확인을 기록했습니다. 아래 지원은 그 뒤에 안내하는 후속 지원입니다.")
    rec = run["rec"]
    rules = policy.load()
    st.caption(f"효과 추정: {METHOD_LABELS[run['method']]} · 운영 규칙 v{rules['version']} "
               f"(실험 후보에 반영한 장기 기억 {len(rules['memory_cycles'])}개 주기)")
    if run["excluded"]:
        st.info("이 이용자에게서 제외한 지원: " + ", ".join(SUPPORT_LABELS[s] for s in run["excluded"]))
    if run["info"]["main_reason"] == "운영 불만" and not follow_up:
        st.warning("운영 불만은 아이템 지원으로 풀기 어렵습니다. **문의 답변을 먼저** 처리해 주세요.")
    if rec["default"] and rec["weak"] and not run["decision"]:
        # 초안이 있으면 확인란은 아래 '담당자 결정'에 한 번만 둔다.
        allowed = redo_gate(run) if not run["support"] else (
            run["redo"] or not final_decision(run["user_id"]) or st.session_state.get(f"redo_{run['id']}", False))
        with st.container(border=True, key=f"weak_panel_{run['id']}"):
            st.warning(
                "**근거 약함 — 기본 추천을 확정으로 내지 않습니다.**  \n"
                f"{rec['evidence']['reason']}  \n"
                "실험 후보로 시험하거나, 보류군에 넣어 지원 없이 14일 뒤 결과를 관찰해 주세요. "
                "보류군 결과는 지원 효과를 확인하는 비교 기준이 됩니다."
            )
            if st.button("보류군에 넣기 (지원하지 않고 관찰)", key=f"holdout_{run['id']}", disabled=not allowed):
                write_log(run["user_id"], DECISION_HOLDOUT, rec["default"][0], kind=KIND_DEFAULT,
                          evidence=rec["evidence"])
                run["decision"] = DECISION_HOLDOUT
                st.rerun()
    if run["decision"] == DECISION_HOLDOUT:
        st.info("보류군에 넣었습니다. 지원과 메시지 없이 14일 뒤 결과를 봅니다. 처리 기록에 남았습니다.")
    if rec["default"]:
        left, right = st.columns(2)
        with left:
            candidate_card(run, user, KIND_DEFAULT, rec["default"])
        with right:
            if rec["experiment"]:
                candidate_card(run, user, KIND_EXPERIMENT, rec["experiment"])
            else:
                with st.container(border=True):
                    st.markdown("#### :material/science: 실험 후보")
                    st.write("이번에는 없습니다. 톰슨 샘플링도 기본 추천과 같은 지원을 골랐습니다.")
        before = policy.previous(rules)
        if before:
            s0, p0 = top_choice(run["user_id"], before, run["method"])
            s1, p1 = top_choice(run["user_id"], rules, run["method"])
            st.info(
                "**회고 반영 전후** (기본 추천은 추정 효과로 정하므로 그대로이고, 실험 후보의 확률이 바뀝니다)  \n"
                f"전 (v{before['version']}): {policy.grade_of(user.risk, before)} · 말투 {before['tone']} · "
                f"톰슨 선택 확률 1위 {SUPPORT_LABELS.get(s0, '없음')} (선택 확률 {p0:.0%})  \n"
                f"후 (v{rules['version']}): {policy.grade_of(user.risk, rules)} · 말투 {rules['tone']} · "
                f"톰슨 선택 확률 1위 {SUPPORT_LABELS.get(s1, '없음')} (선택 확률 {p1:.0%})"
            )
    else:
        st.info(f"추정 효과가 {MIN_EFFECT:.0%}p 이상인 지원이 없어 추천하지 않습니다.")

    with st.expander("모든 지원 비교"):
        rows = []
        for s, e in rec["ranked"]:
            after, after_grade = what_if(user.risk, e)
            rows.append({"지원": SUPPORT_LABELS[s], "추정 이탈 감소(%p)": round(e * 100, 1),
                         "지원 후 위험도": f"{after:.0%}", "지원 후 등급": after_grade,
                         "톰슨 선택 확률 (뽑힐 확률)": f"{rec['probs'][s]:.0%}" if s in rec["probs"] else "-",
                         "비고": "제외됨" if s in run["excluded"] else
                                 ("" if s in rec["eligible"] else "대상 아님")})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("톰슨 선택 확률은 실험 후보를 뽑을 때 그 지원이 뽑힐 확률입니다. 이탈 위험이나 지원 효과가 아닙니다. "
                   "'대상 아님'은 대상 조건을 만족하지 않아 추천하지 않는 지원입니다. 추정 효과는 가상 데이터 기준이며 실제 효과가 아닙니다.")
        options = [s for s in SUPPORTS if s not in run["excluded"] and s in rec["eligible"]]
        if options and not run["decision"]:
            current = run["support"] if run["support"] in options else None
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            other = c1.selectbox("다른 지원을 직접 골라 다시 작성", options,
                                 index=options.index(current) if current else None,
                                 format_func=SUPPORT_LABELS.get, key=f"support_{run['id']}")
            if c2.button("이 지원으로 다시", disabled=other is None or other == run["support"]):
                start_run(run["user_id"], support=other)
                st.rerun()


def message_steps(run):
    draft = run["draft"]
    st.subheader("④ 메시지 초안")
    if draft["source"] == "fixed":
        st.caption(":material/push_pin: **고정 접수 문구** (보상이나 처리 시점을 약속하지 않습니다)")
    elif draft["source"] == "example":
        st.caption(f"{status_tag('예시')} **미리 저장한 예시 문구** (API 키가 없어 실시간 AI 작성이 아닙니다)"
                   + (f" · {draft['note']}" if draft.get("note") else ""), unsafe_allow_html=True)
    else:
        st.caption(":material/smart_toy: AI가 작성")
    if run["feedback"]:
        st.caption("반영한 이전 반려 사유: " + " / ".join(run["feedback"][:3]))
    with st.container(border=True, key="draft_card"):
        st.markdown(f"**{draft['title']}**")
        st.write(draft["body"])

    st.subheader("⑤ 문구 검수")
    st.caption("점검 항목: 과금 유도 · 압박 표현 · 개인 상황 노출 · 아동 안전"
               + (" · 규칙 + AI" if run["ai_checked"] else " · 규칙 검수"))
    if run.get("check_note"):
        st.caption(run["check_note"])
    if run["issues"]:
        show_issues(run["issues"])
    else:
        st.success("걸린 항목이 없습니다.")


def approval_gate(run, title, body, edited):
    """검수에 걸린 문구를 승인해도 되는지. 아동 안전은 고치기 전에는 승인할 수 없다."""
    # 담당자가 고친 문구는 다시 검수한다.
    final_issues = rule_check(f"{title}\n{body}") if edited else run["issues"]
    override = True
    if final_issues:
        if edited:
            show_issues(final_issues)
        if any(i["category"] == BLOCKING for i in final_issues):
            fix = "본문을 고쳐 주세요." if run["inquiry_first"] else "본문을 고치거나 반려해 주세요."
            st.error(f"**아동 안전**에 걸린 문구는 그대로 승인할 수 없습니다. {fix}")
            override = False
        else:
            override = st.checkbox("검수에서 걸린 부분을 확인했고, 그대로 승인합니다", key=f"override_{run['id']}")
    return override


def decision_step(run):
    st.subheader("⑥ 담당자 결정")
    user_id, support, draft = run["user_id"], run["support"], run["draft"]
    kind = kind_of(support, run["rec"])
    evidence = evidence_for(user_id, support)
    weak = evidence and evidence["level"] == EVIDENCE_WEAK
    st.markdown(f"결정 대상: **[{kind}] {SUPPORT_LABELS[support]}**" + (f" · {evidence_tag('근거 약함')} (실험으로 기록)" if weak else ""),
                unsafe_allow_html=True)
    if run["decision"] == DECISION_HOLDOUT:
        st.info("보류군에 넣어 이 초안은 보내지 않습니다.")
        return
    if run["decision"]:
        if run["decision"] == "반려":
            st.error("반려했습니다. 사유는 기록되었고 다음 제안에 반영됩니다.")
            if st.button("반려 사유를 반영해 다시 제안", type="primary"):
                start_run(user_id, redo=True)
                st.rerun()
        else:
            st.success(f"{run['decision']}했습니다. 이용자 화면에 혜택 안내가 표시됩니다. (실제 발송은 하지 않습니다)")
            c1, c2 = st.columns(2)
            if c1.button("이용자 화면 보기"):
                go("user", user_id)
            if c2.button("처리 기록 보기"):
                go("log")
        return

    title = st.text_input("제목", draft["title"], key=f"title_{run['id']}")
    body = st.text_area("본문 (고치면 '수정 후 승인'으로 기록됩니다)", draft["body"], height=120,
                        key=f"body_{run['id']}")
    edited = title.strip() != draft["title"] or body.strip() != draft["body"]
    override = approval_gate(run, title, body, edited)
    allowed = redo_gate(run)

    if st.button("✅ 수정 후 승인" if edited else "✅ 승인", type="primary",
                 disabled=not allowed or not override or not title.strip() or not body.strip()):
        decision = "수정 후 승인" if edited else "승인"
        write_log(user_id, decision, support, title.strip(), body.strip(), source=draft["source"], kind=kind,
                  evidence=evidence_for(user_id, support))
        run["decision"] = decision
        st.rerun()

    with st.expander("반려하기"):
        reason = st.radio("반려 사유", REJECT_REASONS, key=f"reason_{run['id']}")
        note = st.text_input("자세한 사유 (선택, 다음 초안에 반영)", key=f"note_{run['id']}")
        if st.button("반려", disabled=not allowed):
            write_log(user_id, "반려", support, draft["title"], draft["body"], reason, note, draft["source"], kind,
                      evidence=evidence_for(user_id, support))
            run["decision"] = "반려"
            st.rerun()


STEPS = ["감지", "원인 분석", "지원 추천", "메시지 초안", "문구 검수", "담당자 결정"]


def render():
    header("에이전트 실행", "분석 → 지원 추천 → 메시지 초안 → 검수 → 담당자 결정")
    st.caption(FLOW_ASSUMPTION_NOTE)
    if not llm.is_live():
        st.info("API 키가 없어 글 분석과 메시지는 **미리 저장한 예시**를 사용합니다. "
                "위기 신호 감지, 규칙 검수, 위험도·효과 계산은 그대로 동작합니다.")
    user, user_id = pick_user()
    run = st.session_state.get("run")
    shown = run and run["user_id"] == user_id and run["rules_version"] == policy.load()["version"]
    labels = STEPS
    if not shown:
        stage = 0
    elif run["info"]["crisis"]:
        labels = ["감지", "담당자 확인"]
        stage = len(labels) if run["decision"] else 1
    elif run["inquiry_first"]:
        labels = [*STEPS[:2], "문의 먼저 답변", *STEPS[3:5], "담당자 확인"]
        stage = 5
    elif run["support"]:
        stage = len(labels) if run["decision"] else 5
    elif run["decision"] == DECISION_HOLDOUT:
        labels = [*STEPS[:3], STEPS[-1]]
        stage = len(labels)
    else:
        stage = 2
    st.html(stepper(labels, stage, stage if stage < len(labels) else None))
    # 회고로 운영 규칙이 바뀌었으면 이전 실행 결과는 버린다.
    if not shown:
        if st.button("▶ 에이전트 실행", type="primary"):
            start_run(user_id)
            st.rerun()
        return

    if st.button("↻ 처음부터 다시 실행"):
        start_run(user_id)
        st.rerun()
    analysis_step(run, user)
    if run["info"]["crisis"]:
        crisis_step(run)
        return
    cause_step(run)
    if run["inquiry_first"]:
        inquiry_step(run)
        return
    recommend_step(run, user)
    if not run["support"]:
        return
    message_steps(run)
    with st.container(key="decision_card"):
        decision_step(run)
