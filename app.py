# -*- coding: utf-8 -*-
import os
import glob
import tempfile
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

st.set_page_config(page_title="沪深300 · 上市公司财务可视化", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "数据")
POOL_PATH = os.path.join(DATA_DIR, "hs300_pool.parquet")
ETF_DIR = os.path.join(BASE_DIR, "2.FastAPI", "服务器端", "database", "etf历史数据", "除权")


@st.cache_resource
def prepare_stock_dir(data_dir: str) -> str:
    """
    优先检查 data1.zip ~ data4.zip，解压到临时目录并合并；
    如果没有 zip，则使用本地 数据/stocks 目录。
    """
    zip_files = []
    for i in range(1, 5):
        p = os.path.join(data_dir, f"data{i}.zip")
        if os.path.exists(p):
            zip_files.append(p)

    local_stocks = os.path.join(data_dir, "stocks")

    if zip_files:
        extract_root = os.path.join(tempfile.gettempdir(), "hs300_zip_stocks")
        os.makedirs(extract_root, exist_ok=True)

        for z in zip_files:
            try:
                with zipfile.ZipFile(z, "r") as zf:
                    zf.extractall(extract_root)
            except Exception as e:
                print(f"解压失败 {z}: {e}", flush=True)

        # zip 内可能是 stocks/SZ000001/...，也可能是直接 SZ000001/...
        candidate = os.path.join(extract_root, "stocks")
        if os.path.isdir(candidate) and os.listdir(candidate):
            return candidate

        # 如果直接是 SH/SZ 文件夹
        for name in os.listdir(extract_root):
            full = os.path.join(extract_root, name)
            if os.path.isdir(full) and name[:2].upper() in ("SH", "SZ", "BJ"):
                return extract_root

        return extract_root

    return local_stocks


STOCK_DIR = prepare_stock_dir(DATA_DIR)

# 如果 hs300_pool.parquet 也被打进 zip，解压目录里找一下兜底
if not os.path.exists(POOL_PATH):
    alt_pool = os.path.join(os.path.dirname(STOCK_DIR), "hs300_pool.parquet")
    if os.path.exists(alt_pool):
        POOL_PATH = alt_pool

st.title("沪深300 · 上市公司财务可视化")
st.caption("数据来源：东方财富 F10 · 支持搜索沪深300全部公司 · 8 类交互图表 · 拓展 ETF 行情")


@st.cache_data
def load_stock_list():
    """优先从 hs300_pool.parquet 读取全部300家；若没有，则回退扫描 stocks 目录"""
    items = []
    if os.path.exists(POOL_PATH) and os.path.getsize(POOL_PATH) > 0:
        try:
            df = pd.read_parquet(POOL_PATH)
            for _, r in df.iterrows():
                fc = str(r["full_code"])
                nm = str(r.get("name", fc))
                ind = str(r.get("industry", "") or "")
                if os.path.isdir(os.path.join(STOCK_DIR, fc)):
                    items.append((fc, nm, ind))
            if items:
                return items
        except Exception:
            pass

    # 回退：扫描目录
    if os.path.isdir(STOCK_DIR):
        for folder in sorted(os.listdir(STOCK_DIR)):
            if os.path.exists(os.path.join(STOCK_DIR, folder, "dupont_em.parquet")):
                items.append((folder, folder, ""))
    return items


@st.cache_data
def load_file(full_code: str, filename: str) -> pd.DataFrame:
    p = os.path.join(STOCK_DIR, full_code, filename)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return pd.DataFrame()
    try:
        return pd.read_parquet(p)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_pool() -> pd.DataFrame:
    if os.path.exists(POOL_PATH) and os.path.getsize(POOL_PATH) > 0:
        try:
            return pd.read_parquet(POOL_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


stocks = load_stock_list()
if not stocks:
    st.error("数据目录还没有抓取到公司，请先运行 fetch_all_hs300.py")
    st.stop()

options = [
    f"{fc} · {nm}" + (f" · {ind}" if ind else "")
    for fc, nm, ind in stocks
]
selected = st.selectbox("🔍 搜索上市公司（输入代码 / 名称 / 行业）", options)
parts = selected.split(" · ")
current_code = parts[0]
current_name = parts[1]
current_ind_display = parts[2] if len(parts) > 2 else ""

st.markdown(f"### 当前公司：**{current_name}** (`{current_code}`)  {current_ind_display}")

tab1, tab2 = st.tabs(["一、操盘必读", "二、财务分析"])

# =====================================================================
# 一、操盘必读
# =====================================================================
with tab1:
    # ---------- ① 主营收入构成 ----------
    st.subheader("1. 主营收入构成")
    df_mb = load_file(current_code, "chart_main_business.parquet")
    if df_mb.empty:
        st.warning("暂无 main_business 数据")
    else:
        dates = sorted(df_mb["report_date"].dropna().unique(), reverse=True)
        latest_date = dates[0] if dates else ""
        if len(dates) > 1:
            latest_date = st.selectbox("选择报告期", dates, index=0, key="mb_date")

        df_latest = df_mb[df_mb["report_date"] == latest_date]
        dims_all = ["按产品", "按行业", "按地区"]
        dims_available = [d for d in dims_all if not df_latest[df_latest["dimension"] == d].empty]

        if not dims_available:
            st.info(f"当前报告期 {latest_date} 暂无主营构成数据")
        else:
            default_dim = "按产品" if "按产品" in dims_available else dims_available[0]
            selected_dim = st.radio(
                "分类方式",
                dims_all,
                horizontal=True,
                index=dims_all.index(default_dim),
                key="mb_dim",
            )
            sub = df_latest[df_latest["dimension"] == selected_dim].copy()

            if sub.empty:
                fallback_dim = default_dim
                st.warning(
                    f"当前报告期 {latest_date} 未披露「{selected_dim}」构成数据，"
                    f"已自动回退展示「{fallback_dim}」"
                )
                sub = df_latest[df_latest["dimension"] == fallback_dim].copy()
                selected_dim = fallback_dim

            if sub.empty:
                st.info(f"该公司未披露「{selected_dim}」数据")
            else:
                sub = sub.sort_values("income_yi", ascending=False)
                if len(sub) > 8:
                    top = sub.head(8)
                    other_val = sub.iloc[8:]["income_yi"].sum()
                    top = pd.concat([top, pd.DataFrame([{
                        "item_name": "其他", "income_yi": other_val, "ratio_pct": np.nan
                    }])], ignore_index=True)
                    sub = top

                pie_data = [
                    {"name": str(r["item_name"]), "value": round(float(r["income_yi"]), 3)}
                    for _, r in sub.iterrows()
                ]
                options_pie = {
                    "tooltip": {"trigger": "item", "formatter": "{b}<br/>营业收入: {c} 亿元 ({d}%)"},
                    "legend": {"orient": "vertical", "right": "5%", "top": "middle"},
                    "color": ["#ff7f0e", "#ffa940", "#ffd591", "#ffbb96", "#ff7875", "#fa8c16", "#ad4e00", "#d46b08", "#ffc069"],
                    "series": [{
                        "name": selected_dim,
                        "type": "pie",
                        "radius": ["42%", "70%"],
                        "center": ["32%", "50%"],
                        "itemStyle": {"borderRadius": 6, "borderColor": "#fff", "borderWidth": 2},
                        "label": {"show": False},
                        "emphasis": {"label": {"show": True, "fontSize": 15, "fontWeight": "bold"}},
                        "data": pie_data,
                    }],
                }
                col1, col2 = st.columns([1.2, 1])
                with col1:
                    st_echarts(options=options_pie, height="400px", key=f"pie_{current_code}_{selected_dim}_{latest_date}")
                with col2:
                    show_df = sub[["item_name", "income_yi", "ratio_pct"]].copy()
                    show_df.columns = ["业务/行业/地区", "营业收入(亿元)", "占比(%)"]
                    st.dataframe(show_df, use_container_width=True, hide_index=True)

    st.divider()

    # ---------- ② 行业地位（HS300 同行池） ----------
    st.subheader("2. 行业地位")
    df_pool = load_pool()
    used_pool = False
    if not df_pool.empty:
        cur_row = df_pool[df_pool["full_code"] == current_code]
        if not cur_row.empty:
            cur_ind = str(cur_row.iloc[0].get("industry", "") or "").strip()
            if cur_ind:
                peers = df_pool[df_pool["industry"].astype(str) == cur_ind].dropna(subset=["revenue_yi"]).copy()
                if len(peers) >= 2:
                    if len(peers) > 20:
                        top_peers = peers.sort_values("revenue_yi", ascending=False).head(19)
                        cur_peer = peers[peers["full_code"] == current_code]
                        peers = pd.concat([top_peers, cur_peer]).drop_duplicates(subset=["full_code"])
                    peers = peers.sort_values("revenue_yi", ascending=True).reset_index(drop=True)

                    names = peers["name"].astype(str).tolist()
                    values = [round(float(v), 2) for v in peers["revenue_yi"].tolist()]
                    bar_data = [
                        {
                            "value": val,
                            "itemStyle": {"color": "#ff7f0e" if fc == current_code else "#91caff"},
                        }
                        for val, fc in zip(values, peers["full_code"].tolist())
                    ]
                    st.caption(f"同行业（HS300池内）：{cur_ind} · 共 {len(peers)} 家 · 按最新营收(亿元)")
                    options_bar = {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": "3%", "right": "8%", "bottom": "3%", "top": "5%", "containLabel": True},
                        "xAxis": {"type": "value", "name": "营业收入(亿元)"},
                        "yAxis": {"type": "category", "data": names, "axisLabel": {"fontSize": 12}},
                        "series": [{
                            "type": "bar",
                            "data": bar_data,
                            "barMaxWidth": 22,
                            "label": {"show": True, "position": "right", "formatter": "{c} 亿"},
                        }],
                    }
                    st_echarts(options=options_bar, height=f"{max(380, len(names) * 26 + 80)}px", key=f"ind_pool_{current_code}")
                    used_pool = True

    if not used_pool:
        df_ind = load_file(current_code, "chart_industry_status.parquet")
        if df_ind.empty:
            st.info("暂无同行业对比数据（可能该行业在沪深300池中仅此一家，或尚未抓到行业标签）")
        else:
            df_plot = df_ind.dropna(subset=["revenue_yi"]).sort_values("revenue_yi", ascending=True).reset_index(drop=True)
            names = df_plot["name"].astype(str).tolist()
            values = [round(float(v), 2) for v in df_plot["revenue_yi"].tolist()]
            bar_data = [
                {"value": val, "itemStyle": {"color": "#ff7f0e" if is_t else "#91caff"}}
                for val, is_t in zip(values, df_plot["is_target"].tolist())
            ]
            options_bar = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "8%", "bottom": "3%", "top": "5%", "containLabel": True},
                "xAxis": {"type": "value", "name": "营业收入(亿元)"},
                "yAxis": {"type": "category", "data": names, "axisLabel": {"fontSize": 12}},
                "series": [{
                    "type": "bar",
                    "data": bar_data,
                    "barMaxWidth": 22,
                    "label": {"show": True, "position": "right", "formatter": "{c} 亿"},
                }],
            }
            st_echarts(options=options_bar, height=f"{max(380, len(names) * 26 + 80)}px", key=f"ind_{current_code}")

    st.divider()

    # ---------- ③ 估值分析 ----------
    st.subheader("3. 估值分析（PE / PB 历史走势）")
    df_val = load_file(current_code, "valuation_lg_history.parquet")
    if df_val.empty:
        st.warning("暂无估值历史数据")
    else:
        date_col = next((c for c in ["trade_date", "TRADE_DATE", "日期", "date"] if c in df_val.columns), df_val.columns[0])
        df_val[date_col] = pd.to_datetime(df_val[date_col], errors="coerce")
        df_val = df_val.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

        if len(df_val) > 300:
            df_val = df_val.tail(300).copy()

        pe_col = next((c for c in ["pe_ttm", "PE_TTM", "pe"] if c in df_val.columns), None)
        pb_col = next((c for c in ["pb", "PB", "pb_mrq"] if c in df_val.columns), None)

        dates = df_val[date_col].dt.strftime("%Y-%m-%d").tolist()
        series, y_axis = [], []
        if pe_col:
            y_axis.append({"type": "value", "name": "PE(TTM)", "position": "left"})
            series.append({
                "name": "PE(TTM)", "type": "line", "yAxisIndex": 0,
                "showSymbol": False, "smooth": True,
                "lineStyle": {"width": 2, "color": "#ff7f0e"},
                "itemStyle": {"color": "#ff7f0e"},
                "data": [round(float(v), 2) if pd.notna(v) else None for v in df_val[pe_col].tolist()],
            })
        if pb_col:
            y_axis.append({"type": "value", "name": "PB", "position": "right"})
            series.append({
                "name": "PB", "type": "line", "yAxisIndex": 1 if len(y_axis) > 1 else 0,
                "showSymbol": False, "smooth": True,
                "lineStyle": {"width": 2, "color": "#1677ff"},
                "itemStyle": {"color": "#1677ff"},
                "data": [round(float(v), 2) if pd.notna(v) else None for v in df_val[pb_col].tolist()],
            })

        options_val = {
            "tooltip": {"trigger": "axis"},
            "legend": {"data": [s["name"] for s in series]},
            "grid": {"left": "3%", "right": "4%", "bottom": "8%", "containLabel": True},
            "xAxis": {"type": "category", "data": dates, "boundaryGap": False},
            "yAxis": y_axis if y_axis else {"type": "value"},
            "dataZoom": [
                {"type": "inside", "start": 0, "end": 100},
                {"type": "slider", "start": 0, "end": 100, "height": 20, "bottom": 10},
            ],
            "series": series,
        }
        st_echarts(options=options_val, height="420px", key=f"val_{current_code}")

# =====================================================================
# 二、财务分析
# =====================================================================
with tab2:
    st.subheader("1. 归母净利润（年报 · 柱形折线双轴）")
    df_np = load_file(current_code, "chart_netprofit_annual.parquet")
    if df_np.empty:
        st.warning("暂无归母净利润数据")
    else:
        years = df_np["year"].astype(str).tolist()
        np_vals = [round(float(v), 2) for v in df_np["parent_netprofit_yi"].tolist()]
        yoy_vals = [round(float(v), 2) if pd.notna(v) else None for v in df_np["yoy_pct"].tolist()]
        options_np = {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
            "legend": {"data": ["归母净利润(亿元)", "同比增长(%)"]},
            "grid": {"left": "3%", "right": "4%", "bottom": "5%", "containLabel": True},
            "xAxis": {"type": "category", "data": years},
            "yAxis": [
                {"type": "value", "name": "归母净利润(亿元)"},
                {"type": "value", "name": "同比增长(%)", "axisLabel": {"formatter": "{value}%"}},
            ],
            "series": [
                {
                    "name": "归母净利润(亿元)", "type": "bar", "yAxisIndex": 0,
                    "barMaxWidth": 36, "itemStyle": {"color": "#ff7f0e", "borderRadius": [4, 4, 0, 0]},
                    "data": np_vals,
                },
                {
                    "name": "同比增长(%)", "type": "line", "yAxisIndex": 1,
                    "smooth": True, "symbolSize": 7,
                    "lineStyle": {"width": 2.5, "color": "#1677ff"},
                    "itemStyle": {"color": "#1677ff"},
                    "data": yoy_vals,
                },
            ],
        }
        st_echarts(options=options_np, height="420px", key=f"np_{current_code}")

    st.divider()

    st.subheader("2. 收支拆解（桑基图）")
    df_nodes = load_file(current_code, "chart_sankey_nodes.parquet")
    df_links = load_file(current_code, "chart_sankey_links.parquet")
    if df_nodes.empty or df_links.empty:
        st.warning("暂无桑基图数据")
    else:
        nodes = [{"name": str(x)} for x in df_nodes["name"].tolist()]
        links = [
            {"source": str(r["source"]), "target": str(r["target"]), "value": round(float(r["value"]), 3)}
            for _, r in df_links.iterrows()
        ]
        options_sankey = {
            "tooltip": {"trigger": "item", "triggerOn": "mousemove", "formatter": "{b}: {c} 亿元"},
            "series": [{
                "type": "sankey", "layout": "none",
                "left": "5%", "right": "15%", "top": "5%", "bottom": "5%",
                "nodeWidth": 20, "nodeGap": 12,
                "itemStyle": {"borderWidth": 1, "borderColor": "#aaa"},
                "lineStyle": {"color": "gradient", "curveness": 0.5, "opacity": 0.5},
                "label": {"fontSize": 12},
                "emphasis": {"focus": "adjacency"},
                "data": nodes, "links": links,
            }],
        }
        st_echarts(options=options_sankey, height="460px", key=f"sankey_{current_code}")

    st.divider()

    st.subheader("3. 五大财务能力（雷达图）")
    df_radar = load_file(current_code, "chart_radar_metrics.parquet")
    if df_radar.empty:
        st.warning("暂无雷达图数据")
    else:
        r = df_radar.iloc[0]
        indicator = [
            {"name": "盈利能力(ROE)", "max": 100},
            {"name": "偿债能力", "max": 100},
            {"name": "营运能力", "max": 100},
            {"name": "成长能力", "max": 100},
            {"name": "盈利质量", "max": 100},
        ]
        scores = [
            float(r.get("score_profit", 0)),
            float(r.get("score_solvency", 0)),
            float(r.get("score_operation", 0)),
            float(r.get("score_growth", 0)),
            float(r.get("score_quality", 0)),
        ]
        options_radar = {
            "tooltip": {
                "trigger": "item",
                "formatter": (
                    f"报告期: {r.get('report_date','')}<br/>"
                    f"ROE: {r.get('roe',0)}%<br/>"
                    f"资产负债率: {r.get('debt_asset_ratio',0)}%<br/>"
                    f"总资产周转率: {r.get('total_assets_tr',0)} 次<br/>"
                    f"归母净利同比: {r.get('netprofit_yoy',0)}%<br/>"
                    f"销售净利率: {r.get('sale_npr',0)}%"
                ),
            },
            "radar": {
                "indicator": indicator, "radius": "65%",
                "splitArea": {"areaStyle": {"color": ["#fff7e6", "#fff1d6", "#ffebcc"]}},
            },
            "series": [{
                "type": "radar",
                "data": [{
                    "value": scores, "name": current_name,
                    "areaStyle": {"color": "rgba(255, 127, 14, 0.35)"},
                    "lineStyle": {"color": "#ff7f0e", "width": 2},
                    "itemStyle": {"color": "#ff7f0e"},
                }],
            }],
        }
        st_echarts(options=options_radar, height="420px", key=f"radar_{current_code}")

    st.divider()

    st.subheader("4. 股价 K 线（前复权 · 日线）")
    df_k = load_file(current_code, "hist_qfq_daily.parquet")
    if df_k.empty:
        st.warning("暂无 K 线数据")
    else:
        col_map = {}
        for c in df_k.columns:
            cs = str(c)
            if cs in ("日期", "date", "trade_date"):
                col_map[c] = "date"
            elif cs in ("开盘", "open"):
                col_map[c] = "open"
            elif cs in ("收盘", "close"):
                col_map[c] = "close"
            elif cs in ("最高", "high"):
                col_map[c] = "high"
            elif cs in ("最低", "low"):
                col_map[c] = "low"
        df_k = df_k.rename(columns=col_map)
        if all(c in df_k.columns for c in ["date", "open", "close", "high", "low"]):
            df_k["date"] = pd.to_datetime(df_k["date"], errors="coerce")
            df_k = df_k.dropna(subset=["date"]).sort_values("date").tail(180).reset_index(drop=True)
            dates = df_k["date"].dt.strftime("%Y-%m-%d").tolist()
            kdata = [
                [float(r["open"]), float(r["close"]), float(r["low"]), float(r["high"])]
                for _, r in df_k.iterrows()
            ]
            options_k = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
                "grid": {"left": "3%", "right": "4%", "bottom": "12%", "containLabel": True},
                "xAxis": {"type": "category", "data": dates, "boundaryGap": False},
                "yAxis": {"type": "value", "scale": True, "name": "价格(元)"},
                "dataZoom": [
                    {"type": "inside", "start": 40, "end": 100},
                    {"type": "slider", "start": 40, "end": 100, "height": 22, "bottom": 10},
                ],
                "series": [{
                    "name": "日K", "type": "candlestick", "data": kdata,
                    "itemStyle": {
                        "color": "#ef232a", "color0": "#14b143",
                        "borderColor": "#ef232a", "borderColor0": "#14b143",
                    },
                }],
            }
            st_echarts(options=options_k, height="460px", key=f"kline_{current_code}")
        else:
            st.warning(f"K线列不完整：{list(df_k.columns)}")