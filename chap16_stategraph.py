# chap16_stategraph.py — 16장: InsightBot을 StateGraph로
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class BriefingState(TypedDict):
    query: str
    articles: list
    filtered: list
    summary: str
    published: bool


# --- 노드: 상태를 받아 자기 칸만 채워 돌려준다 (16.2) ---
def collect_node(state: BriefingState) -> dict:
    print(f"   [collect] '{state['query']}'로 기사 수집")
    return {"articles": ["기사A(관련)", "기사B(무관)", "기사C(관련)"]}

def filter_node(state: BriefingState) -> dict:
    good = [a for a in state["articles"] if "관련" in a]
    print(f"   [filter] {len(state['articles'])}건 → {len(good)}건 통과")
    return {"filtered": good}

def summarize_node(state: BriefingState) -> dict:
    print(f"   [summarize] {len(state['filtered'])}건 요약")
    return {"summary": f"오늘의 브리핑: {', '.join(state['filtered'])} 관련 동향 정리."}

def publish_node(state: BriefingState) -> dict:
    print(f"   [publish] {state['summary']}")
    return {"published": True}


# --- 그래프 조립 (16.3) ---
builder = StateGraph(BriefingState)
builder.add_node("collect", collect_node)
builder.add_node("filter", filter_node)
builder.add_node("summarize", summarize_node)
builder.add_node("publish", publish_node)
builder.add_edge(START, "collect")
builder.add_edge("collect", "filter")
builder.add_edge("filter", "summarize")
builder.add_edge("summarize", "publish")
builder.add_edge("publish", END)
graph = builder.compile()


if __name__ == "__main__":
    print("=== 그래프 구조 ===")
    print(graph.get_graph().draw_ascii())          # 16.5: 흐름을 그림으로

    print("\n=== 실행 ===")
    result = graph.invoke({"query": "최신 AI 반도체 동향"})
    print("\n최종 상태:")
    for k, v in result.items():
        print(f"  {k}: {v}")
