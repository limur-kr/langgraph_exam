# chap15_chain_vs_graph.py — 15장: 같은 흐름, 두 시선 (LLM 없이 구조만)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# --- (A) 체인 방식: 함수를 한 방향으로 이어 부른다 ---
def collect(x):   return x + ["수집:기사3건"]
def filt(x):      return x + ["필터:2건 통과"]
def summarize(x): return x + ["요약:완료"]

def run_as_chain():
    state = []
    for step in (collect, filt, summarize):     # 한 방향 강물
        state = step(state)
    return state

# --- (B) 그래프 방식: 상태·노드·엣지로 그린다 ---
class S(TypedDict):
    log: list

def node_collect(s):   return {"log": s["log"] + ["수집:기사3건"]}
def node_filter(s):    return {"log": s["log"] + ["필터:2건 통과"]}
def node_summarize(s): return {"log": s["log"] + ["요약:완료"]}

def build_graph():
    g = StateGraph(S)
    g.add_node("collect", node_collect)
    g.add_node("filter", node_filter)
    g.add_node("summarize", node_summarize)
    g.add_edge(START, "collect")
    g.add_edge("collect", "filter")
    g.add_edge("filter", "summarize")
    g.add_edge("summarize", END)
    return g.compile()


if __name__ == "__main__":
    print("[체인] ", run_as_chain())
    print("[그래프]", build_graph().invoke({"log": []})["log"])
