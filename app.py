"""
MarketMind — Professional Dashboard
"""
from __future__ import annotations
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
from graph import build_graph
from config import APP_TITLE, APP_SUBTITLE, APP_VERSION, COIN_ID_MAP

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark background */
.stApp { background: #0a0e1a; }
section[data-testid="stSidebar"] { background: #0f1424 !important; }

/* Cards */
.mm-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
    backdrop-filter: blur(10px);
}
.mm-card:hover {
    border-color: rgba(99,102,241,0.4);
    background: rgba(255,255,255,0.06);
    transition: all 0.2s ease;
}

/* Verdict badge */
.verdict-buy  { background: linear-gradient(135deg,#10b981,#059669); border-radius:12px; padding:8px 20px; color:#fff; font-weight:700; font-size:1.1rem; }
.verdict-sell { background: linear-gradient(135deg,#ef4444,#dc2626); border-radius:12px; padding:8px 20px; color:#fff; font-weight:700; font-size:1.1rem; }
.verdict-hold { background: linear-gradient(135deg,#f59e0b,#d97706); border-radius:12px; padding:8px 20px; color:#fff; font-weight:700; font-size:1.1rem; }

/* Signal pills */
.sig-bullish { background:#10b98122; color:#10b981; border:1px solid #10b98144; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }
.sig-bearish { background:#ef444422; color:#ef4444; border:1px solid #ef444444; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }
.sig-neutral { background:#f59e0b22; color:#f59e0b; border:1px solid #f59e0b44; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }

/* Metric labels */
.metric-label { color:#64748b; font-size:0.75rem; font-weight:500; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:4px; }
.metric-value { color:#f1f5f9; font-size:1.4rem; font-weight:700; }
.metric-sub   { color:#94a3b8; font-size:0.8rem; margin-top:2px; }

/* Section headers */
.section-header { color:#e2e8f0; font-size:1rem; font-weight:600; border-left:3px solid #6366f1; padding-left:12px; margin:24px 0 16px; }

/* Thesis block */
.thesis-block {
    background: rgba(99,102,241,0.08);
    border-left: 3px solid #6366f1;
    border-radius: 0 12px 12px 0;
    padding: 16px 20px;
    color: #cbd5e1;
    font-size: 0.95rem;
    line-height: 1.7;
    font-style: italic;
}

/* Progress bar colour */
.stProgress > div > div > div > div { background: linear-gradient(90deg,#6366f1,#8b5cf6); }

/* Hide Streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### 📊 {APP_TITLE}")
    st.markdown(f"<span style='color:#64748b;font-size:0.8rem;'>v{APP_VERSION}</span>", unsafe_allow_html=True)
    st.markdown("---")

    ticker_input = st.text_input("Ticker Symbol", placeholder="AAPL, BTC, ETH, TSLA…").strip().upper()

    crypto_tickers = list(COIN_ID_MAP.keys())
    if ticker_input in crypto_tickers:
        asset_type = "crypto"
        st.info(f"🔗 Detected as **crypto** asset")
    else:
        asset_type = st.radio("Asset Type", ["stock", "crypto"], horizontal=True)

    st.markdown("---")
    st.markdown("<span style='color:#64748b;font-size:0.75rem;'>Powered by Groq · LangGraph · yfinance · CoinGecko · FRED</span>", unsafe_allow_html=True)
    analyze_btn = st.button("🚀 Analyze", use_container_width=True, type="primary")

# ── Hero header ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='text-align:center;padding:32px 0 8px;'>
  <h1 style='font-size:2.5rem;font-weight:700;background:linear-gradient(135deg,#6366f1,#8b5cf6,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
    📊 {APP_TITLE}
  </h1>
  <p style='color:#64748b;font-size:1rem;margin-top:-8px;'>{APP_SUBTITLE}</p>
</div>
""", unsafe_allow_html=True)

# ── Helper renderers ────────────────────────────────────────────────────────

def _sig_pill(signal: str) -> str:
    cls = {"BULLISH": "sig-bullish", "BEARISH": "sig-bearish"}.get(signal.upper(), "sig-neutral")
    return f"<span class='{cls}'>{signal}</span>"

def _conf_bar(conf: float) -> str:
    pct = int(conf * 100)
    color = "#10b981" if conf >= 0.6 else "#f59e0b" if conf >= 0.4 else "#ef4444"
    return f"""
    <div style='background:rgba(255,255,255,0.06);border-radius:4px;height:6px;margin-top:6px;'>
      <div style='width:{pct}%;background:{color};height:6px;border-radius:4px;transition:width 0.4s;'></div>
    </div>
    <span style='color:#94a3b8;font-size:0.75rem;'>{pct}% confidence</span>
    """

def render_price_chart(price_history, indicators):
    if not price_history:
        return
    dates = [b["date"] for b in price_history]
    opens  = [b["open"]  for b in price_history]
    highs  = [b["high"]  for b in price_history]
    lows   = [b["low"]   for b in price_history]
    closes = [b["close"] for b in price_history]
    vols   = [b["volume"] for b in price_history]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3], vertical_spacing=0.04)

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=dates, open=opens, high=highs, low=lows, close=closes,
        name="Price",
        increasing_line_color="#10b981", decreasing_line_color="#ef4444",
    ), row=1, col=1)

    # Bollinger Bands
    if indicators:
        bb_u = indicators.get("bb_upper")
        bb_m = indicators.get("bb_middle")
        bb_l = indicators.get("bb_lower")
        if bb_u and bb_l:
            fig.add_trace(go.Scatter(x=dates, y=[bb_u]*len(dates), name="BB Upper",
                line=dict(color="rgba(99,102,241,0.25)", dash="dot", width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=dates, y=[bb_l]*len(dates), name="BB Lower",
                line=dict(color="rgba(99,102,241,0.25)", dash="dot", width=1),
                fill="tonexty", fillcolor="rgba(99,102,241,0.04)"), row=1, col=1)
            if bb_m:
                fig.add_trace(go.Scatter(x=dates, y=[bb_m]*len(dates), name="BB Mid",
                    line=dict(color="rgba(99,102,241,0.45)", dash="dot", width=1)), row=1, col=1)

    # Volume
    colors = ["#10b981" if (c or 0) >= (o or 0) else "#ef4444"
              for c, o in zip(closes, opens)]
    fig.add_trace(go.Bar(x=dates, y=vols, name="Volume",
                         marker_color=colors, opacity=0.6), row=2, col=1)

    fig.update_layout(
        height=480, paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
        font=dict(family="Inter", color="#94a3b8", size=11),
        showlegend=False, xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    fig.update_xaxes(gridcolor="#1e293b", showgrid=True)
    fig.update_yaxes(gridcolor="#1e293b", showgrid=True)
    st.plotly_chart(fig, use_container_width=True)

def render_agent_cards(signals, breakdown):
    ICONS = {"price":"📈","sentiment":"📰","onchain":"🔗","macro":"🌍","risk":"⚠️"}
    cols = st.columns(len(signals))
    for i, sig in enumerate(signals):
        agent = sig["agent"]
        bk = (breakdown or {}).get(agent, {})
        with cols[i]:
            st.markdown(f"""
<div class='mm-card'>
  <div style='color:#94a3b8;font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;'>
    {ICONS.get(agent,"🤖")} {agent}
  </div>
  {_sig_pill(sig['signal'])}
  {_conf_bar(sig['confidence'])}
  <div style='color:#cbd5e1;font-size:0.82rem;margin-top:10px;line-height:1.5;'>{sig.get('summary','')}</div>
  <div style='color:#475569;font-size:0.75rem;margin-top:6px;'>weight × {bk.get('weight',1.0)}</div>
</div>
""", unsafe_allow_html=True)

def render_technical_panel(ind):
    if not ind:
        return
    st.markdown("<div class='section-header'>Technical Indicators</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    rsi = ind.get("rsi")
    rsi_color = "#10b981" if rsi and rsi < 30 else "#ef4444" if rsi and rsi > 70 else "#f59e0b"
    with c1:
        st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>RSI (14)</div>
  <div class='metric-value' style='color:{rsi_color};'>{rsi if rsi else 'N/A'}</div>
  <div class='metric-sub'>{'Oversold' if rsi and rsi<30 else 'Overbought' if rsi and rsi>70 else 'Neutral zone'}</div>
</div>""", unsafe_allow_html=True)
    with c2:
        mh = ind.get("macd_hist")
        mcolor = "#10b981" if mh and mh > 0 else "#ef4444"
        st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>MACD Histogram</div>
  <div class='metric-value' style='color:{mcolor};'>{f"{mh:.4f}" if mh else 'N/A'}</div>
  <div class='metric-sub'>{'Bullish momentum' if mh and mh>0 else 'Bearish momentum'}</div>
</div>""", unsafe_allow_html=True)
    with c3:
        chg = ind.get("change_pct_30d")
        ccolor = "#10b981" if chg and chg > 0 else "#ef4444"
        st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>90-Day Change</div>
  <div class='metric-value' style='color:{ccolor};'>{f"{chg:+.2f}%" if chg else 'N/A'}</div>
  <div class='metric-sub'>Current: ${ind.get('current_price', 0):,.4f}</div>
</div>""", unsafe_allow_html=True)
    with c4:
        bb_u = ind.get("bb_upper")
        bb_l = ind.get("bb_lower")
        cp = ind.get("current_price")
        pos = "Near upper band" if (cp and bb_u and cp > bb_u*0.98) else "Near lower band" if (cp and bb_l and cp < bb_l*1.02) else "Within bands"
        st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>Bollinger Position</div>
  <div class='metric-value' style='font-size:1rem;color:#a78bfa;'>{pos}</div>
  <div class='metric-sub'>Upper: {f"${bb_u:,.2f}" if bb_u else 'N/A'} | Lower: {f"${bb_l:,.2f}" if bb_l else 'N/A'}</div>
</div>""", unsafe_allow_html=True)

def render_risk_panel(rm):
    if not rm:
        return
    st.markdown("<div class='section-header'>Risk Metrics</div>", unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col, label, key, suffix, good_low in [
        (c1,"Annualised Volatility","volatility_annualized","%",True),
        (c2,"Sharpe Ratio","sharpe_ratio","",False),
        (c3,"Max Drawdown","max_drawdown","%",True),
        (c4,"VaR 95% (1d)","var_95","%",True),
    ]:
        v = rm.get(key)
        if v is not None:
            if key == "sharpe_ratio":
                clr = "#10b981" if v > 1 else "#f59e0b" if v > 0 else "#ef4444"
            elif key in ("max_drawdown","var_95"):
                clr = "#10b981" if v > -10 else "#f59e0b" if v > -25 else "#ef4444"
            else:
                clr = "#f59e0b" if v < 30 else "#ef4444"
            val_str = f"{v:.2f}{suffix}"
        else:
            clr, val_str = "#64748b", "N/A"
        with col:
            st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>{label}</div>
  <div class='metric-value' style='color:{clr};'>{val_str}</div>
</div>""", unsafe_allow_html=True)

def render_macro_panel(macro):
    if not macro:
        return
    st.markdown("<div class='section-header'>Macro Environment (Live FRED Data)</div>", unsafe_allow_html=True)
    items = [
        ("Fed Funds Rate","fed_funds_rate","%","High rates = headwind"),
        ("CPI Inflation","cpi_yoy","%","Target: <2%"),
        ("Unemployment","unemployment","%","<4% = strong labor"),
        ("GDP Growth","gdp_growth","%","QoQ annualised"),
        ("10-yr Treasury","treasury_10yr","%","Rising = equity pressure"),
        ("VIX Fear Index","vix","","<20 = calm market"),
    ]
    cols = st.columns(6)
    for i,(label,key,suffix,hint) in enumerate(items):
        v = macro.get(key)
        val_str = f"{v:.2f}{suffix}" if v is not None else "N/A"
        with cols[i]:
            st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>{label}</div>
  <div class='metric-value' style='font-size:1.1rem;'>{val_str}</div>
  <div class='metric-sub'>{hint}</div>
</div>""", unsafe_allow_html=True)

# ── Main analysis flow ───────────────────────────────────────────────────────
if analyze_btn:
    if not ticker_input:
        st.warning("Please enter a ticker symbol.")
        st.stop()

    st.markdown("---")

    # Progress
    progress = st.progress(0, text="Initialising analysis pipeline…")
    status   = st.empty()

    steps = [
        (15, "📈 Price Agent — fetching OHLCV & computing indicators…"),
        (30, "📰 Sentiment Agent — scanning news headlines…"),
        (50, "🔗 On-Chain Agent — pulling CoinGecko market data…"),
        (65, "🌍 Macro Agent — querying FRED economic indicators…"),
        (80, "⚠️  Risk Agent — computing Sharpe, VaR, drawdown…"),
        (95, "🤝 Synthesis Agent — generating investment thesis…"),
    ]

    import time
    for pct, msg in steps:
        progress.progress(pct, text=msg)
        status.markdown(f"<span style='color:#64748b;font-size:0.85rem;'>{msg}</span>", unsafe_allow_html=True)
        time.sleep(0.15)

    try:
        graph = build_graph()
        result = graph.invoke({
            "ticker": ticker_input,
            "asset_type": asset_type,
            "agent_signals": [],
            "price_history": None,
            "technical_indicators": None,
            "macro_indicators": None,
            "risk_metrics": None,
            "final_verdict": None,
            "final_confidence": None,
            "reasoning": None,
            "signal_breakdown": None,
            "analysis_timestamp": None,
            "error_log": [],
        })
    except Exception as e:
        progress.empty(); status.empty()
        st.error(f"Analysis failed: {e}")
        st.stop()

    progress.progress(100, text="✅ Analysis complete!")
    time.sleep(0.3)
    progress.empty(); status.empty()

    verdict    = result.get("final_verdict", "HOLD")
    confidence = result.get("final_confidence", 0.0)
    reasoning  = result.get("reasoning", "")
    signals    = result.get("agent_signals", [])
    breakdown  = result.get("signal_breakdown", {})
    price_hist = result.get("price_history")
    indicators = result.get("technical_indicators")
    risk_m     = result.get("risk_metrics")
    macro_m    = result.get("macro_indicators")
    timestamp  = result.get("analysis_timestamp", "")

    # ── Verdict header ────
    verdict_cls = {"BUY":"verdict-buy","SELL":"verdict-sell"}.get(verdict,"verdict-hold")
    conf_pct = int(confidence * 100)
    ts_fmt = ""
    if timestamp:
        try:
            dt = datetime.fromisoformat(timestamp.replace("Z","+00:00"))
            ts_fmt = dt.strftime("%d %b %Y, %H:%M UTC")
        except:
            ts_fmt = timestamp

    col_v, col_c, col_ts = st.columns([1,1,2])
    with col_v:
        st.markdown(f"""
<div class='mm-card' style='text-align:center;'>
  <div class='metric-label'>Final Verdict</div>
  <div style='margin-top:8px;'><span class='{verdict_cls}'>{verdict}</span></div>
</div>""", unsafe_allow_html=True)
    with col_c:
        st.markdown(f"""
<div class='mm-card' style='text-align:center;'>
  <div class='metric-label'>Composite Confidence</div>
  <div class='metric-value' style='color:{"#10b981" if confidence>=0.6 else "#f59e0b" if confidence>=0.4 else "#ef4444"};'>{conf_pct}%</div>
</div>""", unsafe_allow_html=True)
    with col_ts:
        st.markdown(f"""
<div class='mm-card'>
  <div class='metric-label'>Analysis Timestamp</div>
  <div class='metric-value' style='font-size:1rem;'>{ts_fmt or "—"}</div>
  <div class='metric-sub'>{ticker_input} · {asset_type.upper()}</div>
</div>""", unsafe_allow_html=True)

    # ── Agent signal cards ────
    st.markdown("<div class='section-header'>Agent Signals</div>", unsafe_allow_html=True)
    render_agent_cards(signals, breakdown)

    # ── Investment thesis ────
    if reasoning:
        st.markdown("<div class='section-header'>Investment Thesis</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='thesis-block'>{reasoning}</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Price chart ────
    if price_hist:
        st.markdown("<div class='section-header'>Price Chart (90-Day)</div>", unsafe_allow_html=True)
        render_price_chart(price_hist, indicators)

    # ── Technical indicators ────
    render_technical_panel(indicators)

    # ── Risk metrics ────
    render_risk_panel(risk_m)

    # ── Macro panel ────
    render_macro_panel(macro_m)

    # ── Errors ────
    errors = [e for e in (result.get("error_log") or []) if e]
    if errors:
        with st.expander("⚠️ Analysis Warnings", expanded=False):
            for e in errors:
                st.warning(e)

else:
    # Landing state
    st.markdown("""
<div style='text-align:center;padding:80px 20px;'>
  <div style='font-size:4rem;margin-bottom:16px;'>📊</div>
  <h2 style='color:#e2e8f0;font-weight:600;'>Professional AI Market Analysis</h2>
  <p style='color:#64748b;max-width:500px;margin:0 auto;line-height:1.7;'>
    Enter a ticker symbol and click <strong>Analyze</strong> to run the full multi-agent pipeline —
    technical, sentiment, on-chain, macro, and risk analysis synthesised into a single verdict.
  </p>
  <div style='margin-top:32px;display:flex;justify-content:center;gap:12px;flex-wrap:wrap;'>
    <span style='background:rgba(99,102,241,0.1);border:1px solid rgba(99,102,241,0.3);border-radius:8px;padding:6px 14px;color:#a78bfa;font-size:0.85rem;'>📈 Technical Analysis</span>
    <span style='background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);border-radius:8px;padding:6px 14px;color:#10b981;font-size:0.85rem;'>📰 News Sentiment</span>
    <span style='background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);border-radius:8px;padding:6px 14px;color:#f59e0b;font-size:0.85rem;'>🔗 On-Chain Metrics</span>
    <span style='background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.3);border-radius:8px;padding:6px 14px;color:#8b5cf6;font-size:0.85rem;'>🌍 FRED Macro Data</span>
    <span style='background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);border-radius:8px;padding:6px 14px;color:#ef4444;font-size:0.85rem;'>⚠️ Risk Metrics</span>
  </div>
</div>
""", unsafe_allow_html=True)