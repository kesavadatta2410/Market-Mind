# 📊 MarketMind AI

> **Multi-Agent Financial Intelligence Platform** — combines technical analysis, news sentiment, on-chain metrics, macroeconomic indicators, and statistical risk into a single AI-powered verdict.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-purple?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.3%2070B-orange?style=flat-square)](https://console.groq.com)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?style=flat-square)](https://streamlit.io)

---

## Architecture

```mermaid
graph LR
    A[User Input\nTicker + Type] --> B[Price Agent\nRSI · MACD · BBands]
    B --> C[Sentiment Agent\nNewsAPI Headlines]
    C --> D[On-Chain Agent\nCoinGecko Metrics]
    D --> E[Macro Agent\nFRED Live Data]
    E --> F[Risk Agent\nSharpe · VaR · Drawdown]
    F --> G[Synthesis Agent\nWeighted Vote + LLM Thesis]
    G --> H[Dashboard\nVerdict · Charts · Cards]
```

## Agent Overview

| Agent | Data Source | Analysis |
|-------|-------------|----------|
| 📈 **Price** | yfinance (90d OHLCV) | RSI · MACD · Bollinger Bands · Volume trend |
| 📰 **Sentiment** | NewsAPI (15 headlines) | News tone, deduplication, source diversity |
| 🔗 **On-Chain** | CoinGecko | Market cap · 24h volume · ATH distance · momentum |
| 🌍 **Macro** | FRED API | Fed funds rate · CPI · Unemployment · VIX · GDP |
| ⚠️ **Risk** | Computed from OHLCV | Annualised volatility · Sharpe ratio · Max drawdown · VaR 95% |
| 🤝 **Synthesis** | All agent outputs | Confidence-weighted scoring · LLM investment thesis |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/your-username/MarketMind.git
cd MarketMind

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
copy .env.example .env
# Edit .env with your keys

# 5. Run
streamlit run app.py
```

---

## Configuration

Copy `.env.example` → `.env` and fill in:

| Variable | Required | Source |
|----------|----------|--------|
| `GROQ_API_KEY` | ✅ Yes | [console.groq.com](https://console.groq.com) |
| `NEWS_API_KEY` | ⚡ Optional | [newsapi.org](https://newsapi.org) |
| `FRED_API_KEY` | ⚡ Optional | [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) |

Optional keys degrade gracefully — the system returns NEUTRAL signals for those agents.

---

## Supported Assets

**Stocks** — any valid yfinance ticker (e.g. `AAPL`, `TSLA`, `NVDA`, `MSFT`)

**Crypto** — auto-detected for: `BTC`, `ETH`, `SOL`, `BNB`, `XRP`, `ADA`, `DOGE`, `AVAX`, `DOT`, `MATIC`, `LINK`, `UNI`, `LTC`, `ATOM`, `TRX`, `NEAR`, `APT`, `ARB`, `OP`, `SUI`

---

## Project Structure

```
MarketMind/
├── app.py                  # Streamlit dashboard (dark glassmorphism UI)
├── graph.py                # LangGraph pipeline definition
├── state.py                # Shared TypedDict state
├── config.py               # Centralised settings & env validation
├── logger.py               # Structured logging
├── agents/
│   ├── __init__.py         # Shared LLM instance, JSON parser, retry decorator
│   ├── price_agent.py      # RSI, MACD, Bollinger Bands, OHLCV history
│   ├── sentiment_agent.py  # NewsAPI, deduplication
│   ├── onchain_agent.py    # CoinGecko market data
│   ├── macro_agent.py      # FRED live macro indicators
│   ├── risk_agent.py       # Sharpe, VaR, drawdown
│   └── synthesis_agent.py  # Weighted vote + LLM thesis
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Tech Stack

- **LLM**: Groq · `llama-3.3-70b-versatile` (fast inference)
- **Orchestration**: LangGraph (stateful multi-agent graph)
- **Price Data**: yfinance
- **News**: NewsAPI
- **Crypto**: CoinGecko
- **Macro**: FRED (St. Louis Fed)
- **UI**: Streamlit + Plotly (candlestick, volume)

---

## License

MIT © 2025 MarketMind Contributors
