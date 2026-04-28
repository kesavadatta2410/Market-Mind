"""
MarketMind — LangGraph Pipeline
"""
from langgraph.graph import StateGraph, END
from state import MarketState
from agents.price_agent import price_agent
from agents.sentiment_agent import sentiment_agent
from agents.onchain_agent import onchain_agent
from agents.macro_agent import macro_agent
from agents.risk_agent import risk_agent
from agents.synthesis_agent import synthesis_agent


def build_graph():
    builder = StateGraph(MarketState)
    builder.add_node("price", price_agent)
    builder.add_node("sentiment", sentiment_agent)
    builder.add_node("onchain", onchain_agent)
    builder.add_node("macro", macro_agent)
    builder.add_node("risk", risk_agent)
    builder.add_node("synthesis", synthesis_agent)
    builder.set_entry_point("price")
    builder.add_edge("price", "sentiment")
    builder.add_edge("sentiment", "onchain")
    builder.add_edge("onchain", "macro")
    builder.add_edge("macro", "risk")
    builder.add_edge("risk", "synthesis")
    builder.add_edge("synthesis", END)
    return builder.compile()


# Keep backward-compatible singleton for direct imports
graph = build_graph()
