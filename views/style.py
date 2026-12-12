"""화면 공통 스타일. app.py 에서 한 번만 호출한다. 방향과 토큰은 docs/DESIGN_BRIEF.md, 색·글꼴 기준은 .streamlit/config.toml 과 같다.

디자인 방향 "관제 패널": 짙은 남색 사이드바 + 밝은 종이색 작업면. 가장 크게 쓰는 것은 숫자(900)와 등급 색 띠 하나.
색만으로 구분하지 않는다(항상 글자 병기). 글자·배경 대비는 모두 4.5:1 이상.
호박색(AMBER)은 가설·가상·예시·근거 약함에만 쓴다. 등급 색은 호박을 쓰지 않는 붉은 계열 명도 단계다.
"""
import streamlit as st

INK = "#17202F"
MUTED = "#4A5568"
ACCENT = "#0F5C5A"
LINE = "#D3D9E3"
SURFACE = "#FFFFFF"
AMBER = "#7A4300"
AMBER_BG = "#FDF3DC"
RAIL = "#111A2C"

# 등급 색 띠: (글자색, 배경, 테두리, 채움색). 명도가 단계적으로 진해지고, 심각만 채워서 모양으로도 구분한다.
GRADE_STYLE = {
    "관심": ("#3A4558", "#E8EBF1", "#A9B2C1", "#8A94A6"),
    "주의": ("#7B2F25", "#F9E4DF", "#DDA9A0", "#E3A89D"),
    "경고": ("#5E120C", "#F2AEA2", "#C65240", "#D9604B"),
    "심각": ("#FFFFFF", "#9B1B1B", "#7F1414", "#9B1B1B"),
}
# 표 셀용 옅은 단계 색 (글자색, 배경)
TABLE_GRADE = {"관심": ("#3A4558", "#EEF0F4"), "주의": ("#7B2F25", "#FBEEEB"), "경고": ("#5E120C", "#F8D9D3"), "심각": ("#7F1414", "#F3BDB4")}
GRADE_LEVEL = {"관심": 1, "주의": 2, "경고": 3, "심각": 4}
# 상태: 가설·가상·예시는 호박색, 실제는 청록. 글자 + 얇은 테두리.
STATUS_COLORS = {"가설": AMBER, "가상": AMBER, "예시": AMBER, "실제": ACCENT}
# 근거 확신도: 약함은 호박, 충분은 청록.
EVIDENCE_STYLE = {"근거 약함": (AMBER, AMBER_BG), "근거 충분": ("#0B4F4D", "#E0F0EE")}

_BRAND_MARK = (
    "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='8' fill='%237ADBD1'/%3E"
    "%3Crect x='7' y='17' width='4' height='8' rx='1' fill='%23111A2C'/%3E"
    "%3Crect x='14' y='12' width='4' height='13' rx='1' fill='%23111A2C'/%3E"
    "%3Crect x='21' y='7' width='4' height='18' rx='1' fill='%23111A2C'/%3E%3C/svg%3E\")"
)

# 등급 카드 4장(키 kpi_grades): 왼쪽부터 심각·경고·주의·관심. 명도 단계 + 글자.
_RAMP_CARDS = "".join(
    f"""
.st-key-kpi_grades [data-testid="stColumn"]:nth-child({i}) [data-testid="stMetric"] {{
  background: {GRADE_STYLE[g][1]}; border-color: {GRADE_STYLE[g][2]}; }}
.st-key-kpi_grades [data-testid="stColumn"]:nth-child({i}) [data-testid="stMetric"] * {{ color: {GRADE_STYLE[g][0]} !important; }}"""
    for i, g in enumerate(["심각", "경고", "주의", "관심"], start=1)
)

_CSS = f"""
/* ---------- 바탕·글자 ---------- */
.block-container {{ padding-top: 4.25rem; max-width: 1240px; }}
.stMainBlockContainer {{ font-size: 0.9375rem; }}
h1, h2, h3, h4, h5 {{ color: {INK}; letter-spacing: -0.02em; }}
.stMainBlockContainer h1 {{ font-size: 2.25rem; font-weight: 900; letter-spacing: -0.035em; line-height: 1.2; padding: 0; }}
/* 절 제목: 아래 가는 선으로 구획을 만든다 */
.stMainBlockContainer [data-testid="stHeading"] h2, .stMainBlockContainer [data-testid="stHeading"] h3 {{
  font-size: 1.25rem; font-weight: 700; padding: 1.25rem 0 0.5rem; margin: 0; border-bottom: 1px solid {LINE}; }}
.stMainBlockContainer h4 {{ font-size: 1.05rem; font-weight: 700; }}
.stMainBlockContainer h5 {{ font-size: 0.95rem; font-weight: 700; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED} !important; opacity: 1; font-size: 0.8125rem; line-height: 1.55; }}
[data-testid="stAlert"] p {{ color: {INK}; }}
[data-testid="stAlertContentInfo"] {{ color: {INK}; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]), [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{ background: #E4ECEC; border-radius: 0.625rem; }}

/* ---------- 사이드바(레일) ---------- */
[data-testid="stSidebar"] {{ background: {RAIL}; border-right: 0; }}
[data-testid="stSidebarHeader"] {{ padding-bottom: 0.25rem; }}
[data-testid="stSidebarHeader"]::before {{
  content: "포켓트윈"; order: -1; flex: 1; color: #FFFFFF; font-size: 1.375rem; font-weight: 900; letter-spacing: -0.03em;
  padding-left: 2.6rem; line-height: 2rem; background: {_BRAND_MARK} no-repeat left center / 2rem 2rem; }}
[data-testid="stSidebarNav"]::before {{
  content: "이탈 조기경보 · 운영 콘솔"; display: block; color: #AEB9CF; font-size: 0.8125rem; font-weight: 500;
  padding: 0 1rem 0.9rem 1rem; margin-bottom: 0.4rem; border-bottom: 1px solid #2B3957; }}
[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] p {{ color: #9AA7C0; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.02em; }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{ color: #DCE3F0; border-radius: 0.5rem; }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] * {{ color: inherit; }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{ background: #1B2842; }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{ background: #2A3B5F; color: #FFFFFF; font-weight: 700; }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] * {{ color: #FFFFFF; font-weight: 700; }}
/* 가상 데이터 공지: 호박색 유지 */
[data-testid="stSidebar"] [data-testid="stAlert"], [data-testid="stSidebar"] [data-testid="stAlertContainer"] {{
  background: #2C2412 !important; border: 1px solid #8A6A24; border-radius: 0.625rem; }}
[data-testid="stSidebar"] [data-testid="stAlert"] p {{ color: #F6E2B5; font-size: 0.8125rem; line-height: 1.55; }}
[data-testid="stSidebar"] [data-testid="stAlert"] svg {{ color: #E8BE62; fill: #E8BE62; }}

/* ---------- 페이지 머리: 제목 + 한 줄 목적 + 상태 칩 ---------- */
.tw-pagehead {{ margin: 0.1rem 0 0.75rem; padding-bottom: 1rem; border-bottom: 2px solid {INK}; }}
.tw-purpose {{ color: {MUTED}; font-size: 1rem; line-height: 1.5; margin: 0 0 0.65rem; max-width: 62ch; }}
.tw-chips {{ display: flex; flex-wrap: wrap; gap: 0.4rem; }}
.tw-chip {{ display: inline-block; padding: 0 0.6rem; border: 1px solid {LINE}; border-radius: 999px; background: {SURFACE};
  color: {INK}; font-size: 0.8125rem; font-weight: 500; line-height: 1.7rem; white-space: nowrap; }}
.tw-chip.virtual {{ color: {AMBER}; border-color: {AMBER}; background: {AMBER_BG}; font-weight: 700; }}

/* ---------- 숫자 카드(KPI): 라벨은 작게, 값은 크게 ---------- */
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 0.75rem; padding: 0.8rem 1.1rem 0.85rem;
  box-shadow: 0 1px 2px rgba(17,26,44,0.06); }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.8125rem; font-weight: 700; }}
[data-testid="stMetricValue"] {{ font-size: 2.25rem; font-weight: 900; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div, [data-testid="stMetricValue"] p {{
  white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere; line-height: 1.2; }}
[data-testid="stMetricDelta"] {{ color: {MUTED}; font-size: 0.75rem; }}
{_RAMP_CARDS}
/* 글자로 된 값(예: 위기 2 · 아동 안전 0)은 숫자보다 작게 */
.st-key-kpi_counts [data-testid="stColumn"]:nth-child(4) [data-testid="stMetricValue"] {{ font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; }}
/* 등급 분포 띠 */
.tw-ramp {{ display: flex; height: 2.25rem; border-radius: 0.5rem; overflow: hidden; border: 1px solid {LINE}; margin: 0.25rem 0 0.25rem; }}
.tw-ramp span {{ display: flex; align-items: center; padding: 0 0.6rem; font-size: 0.8125rem; font-weight: 700; white-space: nowrap; overflow: hidden; }}
.tw-ramp-note {{ color: {MUTED}; font-size: 0.8125rem; margin-bottom: 0.5rem; }}

/* ---------- 태그 ---------- */
.tw-tag {{ display: inline-block; padding: 0 8px; border: 1px solid; border-radius: 6px;
  font-size: 0.8125rem; font-weight: 500; line-height: 1.55; white-space: nowrap; vertical-align: baseline; }}
.tw-tag.status {{ background: transparent; }}
.tw-tag.grade {{ font-weight: 700; display: inline-flex; align-items: center; gap: 6px; }}
.tw-pips {{ display: inline-flex; align-items: flex-end; gap: 2px; height: 11px; }}
.tw-pips i {{ display: block; width: 3px; border-radius: 1px; background: currentColor; opacity: 0.25; }}
.tw-pips i:nth-child(1) {{ height: 5px; }} .tw-pips i:nth-child(2) {{ height: 7px; }}
.tw-pips i:nth-child(3) {{ height: 9px; }} .tw-pips i:nth-child(4) {{ height: 11px; }}
.tw-pips i.on {{ opacity: 1; }}
.tw-notice {{ color: {MUTED}; font-size: 0.8125rem; line-height: 1.8; margin: -0.25rem 0 0.75rem; }}
.tw-label {{ color: {MUTED}; font-size: 0.8125rem; font-weight: 700; line-height: 1.6; margin-bottom: 0.25rem; }}

/* ---------- 단계 표시(에이전트 실행) ---------- */
.tw-steps {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.25rem 0 0.5rem; }}
.tw-step {{ display: inline-flex; align-items: center; gap: 0.4rem; padding: 0 0.75rem 0 0.4rem; border: 1px solid {LINE}; border-radius: 999px;
  background: {SURFACE}; color: {MUTED}; font-size: 0.8125rem; line-height: 1.75rem; }}
.tw-step b {{ display: inline-block; min-width: 1.2rem; height: 1.2rem; line-height: 1.2rem; text-align: center; border-radius: 50%;
  background: #E3E7EF; color: {INK}; font-size: 0.75rem; }}
.tw-step.done {{ color: {INK}; }}
.tw-step.done b {{ background: {ACCENT}; color: #FFFFFF; }}
.tw-step.now {{ color: #FFFFFF; background: {RAIL}; border-color: {RAIL}; font-weight: 700; }}
.tw-step.now b {{ background: #7ADBD1; color: {RAIL}; }}

/* ---------- 카드: 결정이 필요한 곳 ---------- */
[class*="st-key-rule_off"] {{ background: transparent; }}
[class*="st-key-rule_off"] p {{ color: {MUTED}; }}
[class*="st-key-rule_hit"] {{ border-color: {INK}; background: {SURFACE}; }}
/* 근거 약함=호박 전체 테두리, 확인 필요=청록 전체 테두리 */
[class*="st-key-weak_"]:not([class*="st-key-weak_full"]) {{ border: 1px solid {AMBER} !important; background: {AMBER_BG}; }}
[class*="st-key-weak_panel"] [data-testid="stAlert"], [class*="st-key-weak_panel"] [data-testid="stAlert"] * {{ background: transparent !important; }}
[class*="st-key-review"], .st-key-decision_card, .st-key-draft_card {{ background: {SURFACE}; border: 1px solid {ACCENT} !important;
  border-radius: 0.875rem; box-shadow: 0 2px 4px rgba(17,26,44,0.06), 0 10px 24px rgba(17,26,44,0.06); }}
[class*="st-key-review"] [data-testid^="stBaseButton-primary"], .st-key-decision_card [data-testid^="stBaseButton-primary"] {{ min-height: 3.1rem; padding: 0.5rem 2rem; font-size: 1.1rem; }}
.st-key-decision_card {{ border-width: 2px !important; padding: 1.25rem 1.5rem 1.5rem !important; }}
.st-key-draft_card {{ border: 1px solid {LINE} !important; box-shadow: 0 1px 2px rgba(17,26,44,0.06); }}
[data-testid="stExpander"] {{ background: {SURFACE}; border-radius: 0.75rem; }}

/* ---------- 버튼: 주 행동 하나가 먼저 보이게 ---------- */
[data-testid^="stBaseButton-primary"] {{ min-height: 2.75rem; padding: 0.4rem 1.4rem; font-size: 1rem; font-weight: 700;
  box-shadow: 0 1px 2px rgba(17,26,44,0.2), 0 6px 14px rgba(15,92,90,0.22); }}
[data-testid^="stBaseButton-secondary"] {{ min-height: 2.5rem; font-weight: 500; background: {SURFACE}; }}
[data-testid^="stBaseButton-primary"]:disabled {{ box-shadow: none; }}

/* 선택한 필터를 한 줄에 숨기지 않고 입력란 안에서 줄바꿈한다. */
.st-key-risk_filters [data-testid="stMultiSelectTagsContainer"] {{
  flex-wrap: wrap; height: auto; mask-image: none;
}}
.st-key-risk_filters [data-rac][role="group"]:has(> [data-testid="stMultiSelectTagsContainer"]) {{
  height: auto; max-height: none;
}}
/* 숫자 카드 라벨은 잘라내지 않고 줄바꿈한다. */
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}}

/* ---------- 탭·표·차트 ---------- */
[data-baseweb="tab-list"] {{ gap: 0.25rem; border-bottom: 1px solid {LINE}; }}
[data-baseweb="tab"] {{ height: 2.9rem; padding: 0 1rem; }}
[data-baseweb="tab"] p {{ font-size: 0.95rem; font-weight: 700; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ max-width: 100%; border: 1px solid {LINE}; border-radius: 0.75rem; overflow: hidden;
  background: {SURFACE}; box-shadow: 0 1px 2px rgba(17,26,44,0.05); }}
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 0.75rem;
  padding: 0.75rem 0.75rem 0.25rem; box-shadow: 0 1px 2px rgba(17,26,44,0.05); }}
[data-testid="stChatMessage"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 0.75rem; }}

@media (max-width: 640px) {{
  .block-container {{ padding: 3.5rem 1rem 3rem; }}
  .stMainBlockContainer h1 {{ font-size: 1.75rem; }}
  [data-testid="stMetricValue"] {{ font-size: 1.75rem; }}
  .tw-tag, .tw-chip {{ white-space: normal; }}
  .tw-ramp span {{ padding: 0 0.35rem; font-size: 0.75rem; }}
  /* 숫자 카드는 한 줄에 두 개씩: 세로로 길게 쌓이지 않게 */
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{ min-width: calc(50% - 0.5rem); flex: 1 1 calc(50% - 0.5rem); }}
}}
"""


def inject_css():
    st.html(f"<style>{_CSS}</style>")


def grade_tag(grade):
    color, bg, border, _ = GRADE_STYLE[grade]
    pips = "".join(f"<i class='on'></i>" if n < GRADE_LEVEL[grade] else "<i></i>" for n in range(4))
    return (f"<span class='tw-tag grade' style='color:{color};background:{bg};border-color:{border}'>"
            f"<span class='tw-pips'>{pips}</span>{grade}</span>")


def status_tag(kind):
    """가설 / 가상 / 예시 / 실제 표시. 글자 + 얇은 테두리."""
    color = STATUS_COLORS[kind]
    return f"<span class='tw-tag status' style='color:{color};border-color:{color}'>{kind}</span>"


def evidence_tag(label):
    color, bg = EVIDENCE_STYLE[label]
    return f"<span class='tw-tag' style='color:{color};background:{bg};border-color:{color}'>{label}</span>"


def chip(text, virtual=False):
    return f"<span class='tw-chip{' virtual' if virtual else ''}'>{text}</span>"


def grade_ramp(counts, order):
    """등급 분포 띠. order 는 위험이 큰 등급부터. 칸 너비는 인원에 비례, 글자로 등급과 인원을 함께 적는다."""
    total = sum(counts.get(g, 0) for g in order) or 1
    cells = []
    for g in order:
        n = counts.get(g, 0)
        color, bg, _, fill = GRADE_STYLE[g]
        cells.append(f"<span style='width:{n / total * 100:.2f}%;background:{bg};color:{color}'>{g}&nbsp;{n:,}</span>")
    return f"<div class='tw-ramp'>{''.join(cells)}</div>"


def stepper(labels, done, now=None):
    """단계 표시. done 개수만큼 완료, now 번째(0부터)가 진행 중."""
    out = []
    for i, label in enumerate(labels):
        cls = "now" if i == now else ("done" if i < done else "")
        mark = "✓" if i < done and i != now else str(i + 1)
        out.append(f"<span class='tw-step {cls}'><b>{mark}</b>{label}</span>")
    return f"<div class='tw-steps'>{''.join(out)}</div>"
