"""서울 상권 비교 분석기 (Seoul Commercial District Comparator)

실행:  pip install -r requirements.txt  →  streamlit run app.py
입력:  data/data_dong.csv, data/data_industry.csv, data/dong_boundary.geojson  (preprocess.ipynb 산출물)
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ── 디자인 토큰 ───────────────────────────────────────────────────────────────
BG, PANEL, TEXT, TEXT2, GRID, BORDER = "#FAF8F3", "#FFFFFF", "#333333", "#7A766E", "#ECE8DF", "#E6E1D6"
# 비교 행정동 3색: 기획서 추천색(청·주황·세이지)과 같은 계열에서 채도·명도를 조정해 색 구분·대비 검증 통과
DONG_COLORS = ["#4C7DB8", "#CF8233", "#2F8C66"]
DONG_DASH = ["solid", "dash", "dot"]            # 색 외 보조 구분(선 모양)
DONG_SYMBOL = ["circle", "square", "diamond"]   # 색 외 보조 구분(마커 모양)
IND_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # 고정 순서
OTHER_COLOR = "#C9C4B8"
SEQ_SCALE = [[0, "#eef4fc"], [0.2, "#b6d5f8"], [0.4, "#84b9f3"], [0.6, "#519ced"], [0.8, "#2370cd"], [1, "#0e3d7e"]]
DIV_SCALE = [[0, "#b8323a"], [0.25, "#ec8f8c"], [0.5, "#efefef"], [0.75, "#84b9f3"], [1, "#1757ac"]]
FONT = "Pretendard, 'Noto Sans KR', 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif"

# ── 지표 정의: (컬럼, 단위 포맷, 지도 색상 유형) ───────────────────────────────
METRICS = {
    "총추정매출액": ("총매출_금액", "eok", "seq"),
    "총점포 수": ("총점포_수", "count", "seq"),
    "점포당 매출액": ("점포당_매출액", "man", "seq"),
    "결제 건당 매출액": ("건당_매출액", "won", "seq"),
    "개업률": ("개업률", "pct", "seq"),
    "폐업률": ("폐업률", "pct", "seq"),
    "순개업률": ("순개업률", "pp", "div"),
    "매출 성장률(전년 동기 대비)": ("매출_성장률", "pct", "div"),
    "점포 성장률(전년 동기 대비)": ("점포_성장률", "pct", "div"),
    "프랜차이즈 비율": ("프랜차이즈_비율", "pct", "seq"),
    "업종 다양성": ("업종_다양성", "idx", "seq"),
    "총유동인구": ("총_유동인구", "people", "seq"),
    "총소비액": ("총소비_금액", "eok", "seq"),
}
TS_METRICS = ["총추정매출액", "총점포 수", "점포당 매출액", "개업률", "폐업률",
              "매출 성장률(전년 동기 대비)", "업종 다양성", "총유동인구"]
RADAR_AXES = {"매출 규모": "총매출_금액", "점포당 매출": "점포당_매출액", "순개업률": "순개업률",
              "매출 성장률": "매출_성장률", "업종 다양성": "업종_다양성"}


# ── 포맷 ──────────────────────────────────────────────────────────────────────
def fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if kind == "eok":
        return f"{v / 1e8:,.1f}억 원"
    if kind == "man":
        return f"{v / 1e4:,.0f}만 원"
    if kind == "won":
        return f"{v:,.0f}원"
    if kind == "count":
        return f"{v:,.0f}개"
    if kind == "people":
        return f"{v:,.0f}명"
    if kind == "pct":
        return f"{v:,.1f}%"
    if kind == "pp":
        return f"{v:+.1f}%p"
    if kind == "idx":
        return f"{v:.2f}"
    return f"{v:,.2f}"


def q_label(q):
    q = str(q)
    return f"{q[:4]}년 {q[4]}분기"


def q_short(q):
    q = str(q)
    return f"{q[2:4]}.{q[4]}Q"


# ── 데이터 로딩 (캐싱) ────────────────────────────────────────────────────────
@st.cache_data(show_spinner="데이터를 불러오는 중…")
def load_dong():
    d = pd.read_csv(os.path.join(DATA_DIR, "data_dong.csv"), dtype={"기준_년분기_코드": str, "행정동_코드": str})
    d["표시명"] = d["자치구명"] + " " + d["행정동_코드_명"]
    return d


@st.cache_data(show_spinner="업종 데이터를 불러오는 중…")
def load_industry():
    return pd.read_csv(os.path.join(DATA_DIR, "data_industry.csv"),
                       dtype={"기준_년분기_코드": str, "행정동_코드": str, "서비스_업종_코드": str,
                              "서비스_업종_코드_명": "category"})


@st.cache_data
def load_geo():
    path = os.path.join(DATA_DIR, "dong_boundary.geojson")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def percentile_table(d):
    """분기별 서울 전체 행정동 기준 백분위(0~100). 선택 행정동과 무관하게 고정."""
    out = d[["기준_년분기_코드", "행정동_코드"]].copy()
    for axis, col in RADAR_AXES.items():
        out[axis] = d.groupby("기준_년분기_코드")[col].rank(pct=True) * 100
    return out


# ── 계산 함수 (UI와 분리) ─────────────────────────────────────────────────────
def assign_colors(selected, prev_map):
    """행정동→색상 슬롯 고정: 이미 배정된 동은 색 유지, 새 동은 빈 슬롯 배정."""
    cmap = {c: s for c, s in prev_map.items() if c in selected}
    free = [i for i in range(3) if i not in cmap.values()]
    for c in selected:
        if c not in cmap and free:
            cmap[c] = free.pop(0)
    return cmap


def composition(ind_q, codes, basis, top_n=7):
    """선택 행정동들의 업종 구성. 비교 대상 전체 합계 기준 상위 top_n 업종 + 기타."""
    val = "전체_점포_수" if basis == "점포 수" else "매출_금액"
    sub = ind_q[ind_q["행정동_코드"].isin(codes)].dropna(subset=[val])
    sub = sub[sub[val] > 0]
    if sub.empty:
        return pd.DataFrame(), []
    tot = sub.groupby("서비스_업종_코드_명", observed=True)[val].sum().sort_values(ascending=False)
    top = list(tot.index[:top_n])
    sub = sub.assign(업종=np.where(sub["서비스_업종_코드_명"].isin(top), sub["서비스_업종_코드_명"].astype(str), "기타"))
    g = sub.groupby(["행정동_코드", "업종"], observed=True)[val].sum().reset_index(name="값")
    g["비율"] = g["값"] / g.groupby("행정동_코드")["값"].transform("sum") * 100
    order = top + (["기타"] if (g["업종"] == "기타").any() else [])
    return g, order


def index_series(ts, col, codes):
    """공통 기준 분기(모든 선택 동이 유효값을 가진 첫 분기) = 100 으로 지수화."""
    piv = ts.pivot(index="기준_년분기_코드", columns="행정동_코드", values=col).reindex(columns=codes)
    valid = piv.notna().all(axis=1) & (piv > 0).all(axis=1)
    if not valid.any():
        return None, None
    base_q = valid.idxmax()
    return piv / piv.loc[base_q] * 100, base_q


# ── 공통 그래프 스타일 ───────────────────────────────────────────────────────
def style(fig, height=380, legend=True, **kw):
    layout = dict(
        height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family=FONT, color=TEXT, size=13),
        margin=dict(l=10, r=10, t=30, b=10),
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(family=FONT, color=TEXT, size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12), title_text=""),
    )
    layout.update(kw)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER, tickfont=dict(color=TEXT2))
    return fig


CSS = f"""
<style>
.stApp {{ background:{BG}; color:{TEXT}; }}
[data-testid="stSidebar"] {{ background:#F3F0E8; border-right:1px solid {BORDER}; }}
h1, h2, h3, h4 {{ color:{TEXT}; letter-spacing:-0.01em; }}
.block-container {{ padding-top:2.2rem; max-width:1400px; }}
.sec-title {{ font-size:1.12rem; font-weight:700; margin:1.6rem 0 0.15rem 0; color:{TEXT}; }}
.sec-desc {{ font-size:0.86rem; color:{TEXT2}; margin-bottom:0.6rem; }}
.kpi-card {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; padding:14px 16px 6px 16px; }}
.kpi-head {{ display:flex; align-items:center; gap:8px; font-weight:700; font-size:1.02rem; margin-bottom:2px; }}
.kpi-sw {{ width:12px; height:12px; border-radius:3px; display:inline-block; }}
.kpi-sub {{ font-size:0.8rem; color:{TEXT2}; margin-bottom:6px; }}
.kpi-row {{ display:flex; justify-content:space-between; align-items:baseline; padding:7px 0; border-top:1px solid #F1EEE7; }}
.kpi-lab {{ font-size:0.84rem; color:{TEXT2}; }}
.kpi-val {{ font-size:1.05rem; font-weight:650; font-variant-numeric:tabular-nums; }}
.kpi-dlt {{ font-size:0.76rem; color:{TEXT2}; margin-left:6px; font-variant-numeric:tabular-nums; }}
.footer {{ font-size:0.8rem; color:{TEXT2}; border-top:1px solid {BORDER}; margin-top:2.4rem; padding-top:1rem; line-height:1.65; }}
[data-testid="stPlotlyChart"] {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; padding:6px; }}
</style>
"""


def section(title, desc=None):
    st.markdown(f'<div class="sec-title">{title}</div>', unsafe_allow_html=True)
    if desc:
        st.markdown(f'<div class="sec-desc">{desc}</div>', unsafe_allow_html=True)


# ── 영역 1. 지도 ──────────────────────────────────────────────────────────────
def render_map(dq, geo, metric, sel, cmap, names):
    col, kind, scale = METRICS[metric]
    if geo is None:
        st.info("행정동 경계 파일(data/dong_boundary.geojson)이 없어 지도를 표시할 수 없습니다. preprocess.ipynb의 경계 처리 단계를 실행해 주세요.")
        return
    if col not in dq or dq[col].notna().sum() == 0:
        st.info(f"선택한 분기에 '{metric}' 데이터가 없습니다.")
        return
    v = dq[col]
    hover = [f"<b>{n}</b><br>{metric}: {fmt(x, kind)}" for n, x in zip(dq["표시명"], v)]
    if scale == "div":   # 0 중심, 극단값은 색 범위에서만 잘라냄(값 자체는 툴팁에 그대로)
        lim = float(np.nanpercentile(np.abs(v), 95)) or 1.0
        zmin, zmax, cs = -lim, lim, DIV_SCALE
    else:
        zmin, zmax, cs = float(np.nanpercentile(v, 2)), float(np.nanpercentile(v, 98)), SEQ_SCALE
    fig = go.Figure(go.Choroplethmap(
        geojson=geo, featureidkey="properties.행정동_코드", locations=dq["행정동_코드"], z=v,
        zmin=zmin, zmax=zmax, colorscale=cs, marker_line_color="white", marker_line_width=0.6, marker_opacity=0.88,
        text=hover, hovertemplate="%{text}<extra></extra>",
        colorbar=dict(title=dict(text=metric, side="right", font=dict(size=12)), thickness=12, len=0.75,
                      tickfont=dict(size=11, color=TEXT2), outlinewidth=0),
    ))
    for code in sel:   # 비교 대상 강조: 해당 행정동 색의 굵은 경계선
        fig.add_trace(go.Choroplethmap(
            geojson=geo, featureidkey="properties.행정동_코드", locations=[code], z=[1],
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
            marker_line_color=DONG_COLORS[cmap[code]], marker_line_width=4,
            hovertemplate=f"<b>{names[code]}</b> (비교 대상)<extra></extra>",
        ))
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=37.5636, lon=126.986), zoom=9.6))
    style(fig, height=520, legend=False, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, config={"scrollZoom": True, "displaylogo": False})


# ── 영역 2. KPI ───────────────────────────────────────────────────────────────
def kpi_delta(cur, prev, kind):
    if cur is None or prev is None or pd.isna(cur) or pd.isna(prev):
        return ""
    if kind in ("rate",):
        return f"전년 동기 대비 {cur - prev:+.1f}%p"
    if prev == 0:
        return ""
    return f"전년 동기 대비 {(cur / prev - 1) * 100:+.1f}%"


def render_kpis(dq, sel, cmap):
    cols = st.columns(len(sel))
    for c, code in zip(cols, sel):
        r = dq[dq["행정동_코드"] == code]
        with c:
            if r.empty:
                st.info("선택한 분기에 이 행정동의 데이터가 없습니다.")
                continue
            r = r.iloc[0]
            rows = [
                ("총추정매출액", fmt(r["총매출_금액"], "eok"), kpi_delta(r["총매출_금액"], r["전년_매출"], "ratio")),
                ("총점포 수", fmt(r["총점포_수"], "count"), kpi_delta(r["총점포_수"], r["전년_점포"], "ratio")),
                ("점포당 매출액", fmt(r["점포당_매출액"], "man"), kpi_delta(r["점포당_매출액"], r["전년_점포당_매출액"], "ratio")),
                ("개업률", fmt(r["개업률"], "pct"), kpi_delta(r["개업률"], r["전년_개업률"], "rate")),
                ("폐업률", fmt(r["폐업률"], "pct"), kpi_delta(r["폐업률"], r["전년_폐업률"], "rate")),
                ("매출 성장률", fmt(r["매출_성장률"], "pct"), "전년 동기 대비"),
            ]
            change = r.get("상권변화_유형")
            sub = f"상권변화지표: {change}" if isinstance(change, str) else ""
            body = "".join(
                f'<div class="kpi-row"><span class="kpi-lab">{lab}</span>'
                f'<span><span class="kpi-val">{val}</span><span class="kpi-dlt">{dl}</span></span></div>'
                for lab, val, dl in rows)
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-head"><span class="kpi-sw" style="background:{DONG_COLORS[cmap[code]]}"></span>'
                f'{r["표시명"]}</div><div class="kpi-sub">{sub}&nbsp;</div>{body}</div>', unsafe_allow_html=True)


# ── 영역 3. 레이더 ────────────────────────────────────────────────────────────
def render_radar(pct_q, sel, cmap, names):
    axes = list(RADAR_AXES)
    fig = go.Figure()
    missing = []
    for code in sel:
        r = pct_q[pct_q["행정동_코드"] == code]
        if r.empty:
            missing.append(names[code]); continue
        vals = [r.iloc[0][a] for a in axes]
        if any(pd.isna(v) for v in vals):
            missing.append(names[code])
        color = DONG_COLORS[cmap[code]]
        fig.add_trace(go.Scatterpolar(
            r=vals + vals[:1], theta=axes + axes[:1], name=names[code], mode="lines+markers",
            line=dict(color=color, width=2, dash=DONG_DASH[cmap[code]]),
            marker=dict(size=8, symbol=DONG_SYMBOL[cmap[code]], color=color, line=dict(color="white", width=2)),
            fill="toself", fillcolor=hex_rgba(color, 0.10),
            hovertemplate="<b>" + names[code] + "</b><br>%{theta}: 상위 %{customdata:.0f}% (백분위 %{r:.0f})<extra></extra>",
            customdata=[100 - v if pd.notna(v) else np.nan for v in vals + vals[:1]],
        ))
    fig.update_layout(polar=dict(
        bgcolor=PANEL,
        radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100], tickfont=dict(size=10, color=TEXT2),
                        gridcolor=GRID, linecolor=GRID, angle=90, tickangle=90),
        angularaxis=dict(gridcolor=GRID, linecolor=BORDER, tickfont=dict(size=12, color=TEXT))))
    style(fig, height=420, margin=dict(l=40, r=40, t=50, b=30))
    st.plotly_chart(fig, config={"displaylogo": False})
    if missing:
        st.caption("일부 축의 데이터가 없어 해당 축이 비어 있습니다(예: 전년 동기 데이터 없음): " + ", ".join(missing))


def hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ── 영역 4. 업종 구성 ─────────────────────────────────────────────────────────
def render_composition(ind_q, sel, names, basis):
    g, order = composition(ind_q, sel, basis)
    if g.empty:
        st.info("선택한 행정동·분기의 업종 데이터가 없습니다.")
        return
    unit = "count" if basis == "점포 수" else "eok"
    ylabels = [names[c] for c in sel][::-1]   # 첫 번째 선택 동이 맨 위
    fig = go.Figure()
    for i, ind in enumerate(order):
        part = g[g["업종"] == ind].set_index("행정동_코드").reindex(sel[::-1])
        color = OTHER_COLOR if ind == "기타" else IND_COLORS[i]
        fig.add_trace(go.Bar(
            y=ylabels, x=part["비율"], name=ind, orientation="h",
            marker=dict(color=color, line=dict(color="white", width=2)),
            text=[f"{v:.0f}%" if pd.notna(v) and v >= 7 else "" for v in part["비율"]],
            textposition="inside", insidetextanchor="middle", textfont=dict(color="#222", size=11),
            customdata=np.c_[[fmt(v, unit) for v in part["값"]]],
            hovertemplate="<b>%{y}</b><br>" + ind + "<br>" + basis + ": %{customdata[0]}<br>비율: %{x:.1f}%<extra></extra>",
        ))
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title_text=f"{basis} 기준 구성비")
    style(fig, height=170 + 60 * len(sel), legend=True)
    fig.update_layout(legend=dict(y=-0.32, yanchor="top", orientation="h"), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, config={"displaylogo": False})
    with st.expander("업종 구성 표로 보기"):
        t = g.assign(행정동=g["행정동_코드"].map(names)).pivot(index="업종", columns="행정동", values="비율").reindex(order)
        st.dataframe(t.style.format("{:.1f}%", na_rep="–"))


# ── 영역 5. 시계열 ────────────────────────────────────────────────────────────
def render_timeseries(d, sel, cmap, names, metric, mode, cur_q):
    col, kind, _ = METRICS[metric]
    ts = d[d["행정동_코드"].isin(sel)][["기준_년분기_코드", "행정동_코드", col]]
    if ts[col].notna().sum() == 0:
        st.info(f"선택한 행정동의 '{metric}' 데이터가 없습니다.")
        return
    note = None
    if mode == "기준 시점 대비 지수":
        if kind in ("pp",) or "성장률" in metric:
            note = "성장률은 음수가 될 수 있어 지수로 바꾸면 의미가 왜곡되므로 실제 수치로 표시합니다."
            piv = ts.pivot(index="기준_년분기_코드", columns="행정동_코드", values=col)
        else:
            piv, base_q = index_series(ts, col, sel)
            if piv is None:
                st.info("모든 선택 행정동이 값을 가진 공통 분기가 없어 지수를 계산할 수 없습니다.")
                return
            note = f"기준 시점: {q_label(base_q)} = 100 (모든 선택 행정동에 값이 있는 첫 분기)"
            kind = "index"
    else:
        piv = ts.pivot(index="기준_년분기_코드", columns="행정동_코드", values=col)
    piv = piv.sort_index()
    x = [q_short(q) for q in piv.index]
    fig = go.Figure()
    for code in sel:
        if code not in piv:
            continue
        y = piv[code]
        color = DONG_COLORS[cmap[code]]
        txt = [f"{v:,.1f}" if kind == "index" else fmt(v, kind) for v in y]
        fig.add_trace(go.Scatter(
            x=x, y=y, name=names[code], mode="lines+markers",
            line=dict(color=color, width=2, dash=DONG_DASH[cmap[code]]),
            marker=dict(size=8, symbol=DONG_SYMBOL[cmap[code]], color=color, line=dict(color="white", width=2)),
            text=txt, hovertemplate="<b>" + names[code] + "</b>: %{text}<extra></extra>",
        ))
    if cur_q in piv.index:
        fig.add_vline(x=q_short(cur_q), line=dict(color=TEXT2, width=1, dash="dot"))
        fig.add_annotation(x=q_short(cur_q), y=1.0, yref="paper", text="기준 분기", showarrow=False,
                           font=dict(size=11, color=TEXT2), yanchor="bottom", xanchor="left", xshift=4)
    if kind == "index":
        fig.add_hline(y=100, line=dict(color="#BDB8AD", width=1))
    if "성장률" in metric or kind == "pp":
        fig.add_hline(y=0, line=dict(color="#BDB8AD", width=1))
    ytitle = {"eok": "억 원", "man": "만 원", "count": "개", "people": "명", "pct": "%", "pp": "%p", "idx": "Shannon 지수",
              "index": "지수 (기준=100)", "won": "원"}[kind]
    if kind in ("eok", "man"):
        div = 1e8 if kind == "eok" else 1e4
        for tr in fig.data:
            tr.y = np.array(tr.y, dtype=float) / div
    fig.update_xaxes(title_text="기준년분기", tickangle=0, nticks=12)
    fig.update_yaxes(title_text=f"{metric} ({ytitle})" if kind != "index" else ytitle, tickformat=",")
    style(fig, height=420, hovermode="x unified")
    st.plotly_chart(fig, config={"displaylogo": False})
    if note:
        st.caption(note)


# ── 영역 6. 활동 패턴 ─────────────────────────────────────────────────────────
PATTERNS = {
    "시간대": (["00~06", "06~11", "11~14", "14~17", "17~21", "21~24"], "시간대_", lambda k: f"{k}시"),
    "요일": (["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"], "요일_", lambda k: k[0]),
    "연령대": (["10", "20", "30", "40", "50", "60_이상"], "연령대_", lambda k: "60대 이상" if k == "60_이상" else f"{k}대"),
}


def render_patterns(dq, sel, cmap, names, dim):
    keys, pre, lab = PATTERNS[dim]
    c1, c2 = st.columns(2)
    for holder, src, title in [(c1, "매출_", "추정매출 구성비"), (c2, "인구_", "유동인구 구성비")]:
        cols = [f"{src}{pre}{k}" for k in keys]
        if not all(c in dq for c in cols):
            holder.info(f"{title} 데이터가 없습니다."); continue
        fig = go.Figure()
        for code in sel:
            r = dq[dq["행정동_코드"] == code]
            if r.empty or r[cols].isna().all(axis=1).iloc[0]:
                continue
            v = r[cols].iloc[0].astype(float)
            share = v / v.sum() * 100 if v.sum() > 0 else v * np.nan
            fig.add_trace(go.Bar(
                x=[lab(k) for k in keys], y=share, name=names[code],
                marker=dict(color=DONG_COLORS[cmap[code]], line=dict(color="white", width=2), cornerradius=4),
                hovertemplate="<b>" + names[code] + "</b><br>%{x}: %{y:.1f}%<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08,
                          title=dict(text=title, font=dict(size=14), x=0.01, y=0.98))
        fig.update_yaxes(ticksuffix="%", title_text="구성비")
        style(fig, height=360, margin=dict(l=10, r=10, t=70, b=10))
        fig.update_layout(legend=dict(y=1.0, yanchor="bottom", x=1, xanchor="right"))
        with holder:
            st.plotly_chart(fig, config={"displaylogo": False})


FOOTER = """
<div class="footer">
<b>데이터 출처</b> · 서울 열린데이터광장 「서울시 상권분석서비스」(점포·추정매출·길단위인구·소비·상권변화지표 – 행정동), 2021년 1분기~2026년 2분기 ·
행정동 경계: 통계지리정보서비스(SGIS) 행정동 경계(기준일 2025-06-30)<br>
<b>추정매출의 한계</b> · 추정매출은 카드사 결제 데이터를 바탕으로 추정한 값으로, 현금·계좌이체·온라인 결제 등은 충분히 반영되지 않을 수 있으며 실제 매출과 다를 수 있습니다.
추정매출은 63개 업종(점포 데이터는 100개 업종)에만 제공되므로 <b>점포당 매출액은 매출이 제공된 업종의 점포 수만 분모로 사용</b>합니다.<br>
<b>지표 산식</b> · 개업률·폐업률 = 행정동 전체 개업(폐업) 점포 수 ÷ 전체 점포 수(프랜차이즈 포함) × 100 · 성장률은 전년 동기 대비 ·
업종 다양성 = Shannon 엔트로피(점포 수 기준) · 레이더 차트는 해당 분기 서울시 전체 행정동 중 백분위이며, 종합 순위나 우수 상권 판정이 아닙니다.<br>
<b>행정구역 변경</b> · 일원2동(현 개포3동)은 상권 데이터의 옛 명칭을 사용하며, 상일동은 상일1·2동 경계를 합쳐 표시합니다. 둔촌1동은 재건축으로 일부 분기 매출 데이터가 없습니다.
</div>
"""


# ── 메인 ─────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(page_title="서울 상권 비교 분석기", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    d = load_dong()
    geo = load_geo()
    quarters = sorted(d["기준_년분기_코드"].unique())
    names = d.drop_duplicates("행정동_코드", keep="last").set_index("행정동_코드")["표시명"].to_dict()
    codes_sorted = sorted(names, key=lambda c: names[c])

    # ── 영역 0. 사이드바 ──
    with st.sidebar:
        st.markdown("### 설정")
        cur_q = st.selectbox("기준 연도·분기", quarters[::-1], index=0, format_func=q_label)
        default = [c for c in ["11680640", "11440660", "11200690"] if c in names][:3] or codes_sorted[:2]
        sel = st.multiselect("비교할 행정동 (최대 3개)", codes_sorted, default=default, max_selections=3,
                             format_func=lambda c: names[c], placeholder="행정동 이름으로 검색")
        st.divider()
        map_metric = st.selectbox("지도 표시 지표", list(METRICS), index=0)
        ts_metric = st.selectbox("시계열 표시 지표", TS_METRICS, index=0)
        ts_mode = st.radio("시계열 표시 방식", ["실제 수치", "기준 시점 대비 지수"], horizontal=True)
        st.divider()
        st.caption("지도는 마우스 휠로 확대·축소할 수 있습니다. 비교 행정동은 지도에서 굵은 색 경계선으로 표시됩니다.")

    cmap = assign_colors(sel, st.session_state.get("color_map", {}))
    st.session_state["color_map"] = cmap
    dq = d[d["기준_년분기_코드"] == cur_q]

    st.markdown("## 서울 상권 비교 분석기")
    st.markdown(f'<div class="sec-desc">서울시 425개 행정동의 상권 규모·성과·변화·업종 구성을 비교합니다 · 기준 분기 <b>{q_label(cur_q)}</b></div>',
                unsafe_allow_html=True)

    # 영역 1
    section(f"서울시 상권 지도 · {map_metric}", "행정동에 마우스를 올리면 값을 볼 수 있습니다. 극단값은 색 범위에서만 잘라 표시하며 툴팁에는 실제 값이 나옵니다.")
    render_map(dq, geo, map_metric, sel, cmap, names)

    if not sel:
        st.info("왼쪽 사이드바에서 비교할 행정동을 1~3개 선택해 주세요.")
        st.markdown(FOOTER, unsafe_allow_html=True)
        return

    # 영역 2
    section("상권 핵심 지표 비교", f"{q_label(cur_q)} 기준 · 회색 글씨는 전년 동기 대비 변화")
    render_kpis(dq, sel, cmap)
    with st.expander("비교 표로 보기 · CSV 다운로드"):
        cols = ["총매출_금액", "총점포_수", "점포당_매출액", "건당_매출액", "개업률", "폐업률", "순개업률",
                "매출_성장률", "점포_성장률", "프랜차이즈_비율", "업종_다양성", "총_유동인구", "상권변화_유형"]
        t = dq.set_index("행정동_코드").reindex(sel)[["표시명"] + cols].set_index("표시명").T
        st.dataframe(t)
        st.download_button("비교 결과 CSV 다운로드", t.to_csv(encoding="utf-8-sig").encode("utf-8-sig"),
                           file_name=f"상권비교_{cur_q}.csv", mime="text/csv")

    # 영역 3, 4
    left, right = st.columns([1, 1.25])
    with left:
        section("상권 특성 비교", "해당 분기 서울시 전체 행정동 중 백분위(0~100). 바깥일수록 상대적으로 높음")
        pct = percentile_table(d)
        render_radar(pct[pct["기준_년분기_코드"] == cur_q], sel, cmap, names)
    with right:
        section("업종 구성 비교", "비교 대상 전체 기준 상위 7개 업종 + 기타")
        basis = st.radio("구성 기준", ["점포 수", "매출액"], horizontal=True, label_visibility="collapsed")
        ind = load_industry()
        render_composition(ind[ind["기준_년분기_코드"] == cur_q], sel, names, basis)

    # 영역 5
    section(f"상권 변화 추이 · {ts_metric}", f"{q_label(quarters[0])} ~ {q_label(quarters[-1])} 분기별 추이 · 점선은 선택한 기준 분기")
    render_timeseries(d, sel, cmap, names, ts_metric, ts_mode, cur_q)

    # 영역 6
    section("인구 및 매출 활동 패턴", "절대 규모가 아닌 구성비 비교 · 유동인구(길단위인구)와 추정매출의 구간 정의는 동일")
    dim = st.radio("구분", list(PATTERNS), horizontal=True, label_visibility="collapsed")
    render_patterns(dq, sel, cmap, names, dim)

    st.markdown(FOOTER, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
