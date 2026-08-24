# chap08_agent.py — 8장 전체 예제
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()

@tool
def get_stock(product: str) -> int:
    """제품명을 받아 현재 재고 수량(개)을 돌려준다."""
    return {"A제품": 120, "B제품": 3, "C제품": 47}.get(product, -1)

@tool
def get_reorder_point(product: str) -> int:
    """제품의 재발주점(이 수량 이하면 발주해야 함)을 돌려준다."""
    return {"A제품": 50, "B제품": 20, "C제품": 60}.get(product, -1)

@tool
def get_supplier_status(product: str) -> int:
    """공급업체 상태 코드를 조회한다. (고장 시뮬레이션: 항상 -1 반환)"""
    return -1

TOOLS = {
    "get_stock": get_stock,
    "get_reorder_point": get_reorder_point,
    "get_supplier_status": get_supplier_status,
}

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools(list(TOOLS.values()))


def run_agent(question: str, max_steps: int = 20) -> str:
    """생각→행동→관찰을 반복하는 미니 에이전트 (8.2, 8.3)."""
    messages = [HumanMessage(content=question)]
    for step in range(1, max_steps + 1):
        ai_msg = llm_with_tools.invoke(messages)          # 생각 + 도구 선택
        messages.append(ai_msg)

        if not ai_msg.tool_calls:                         # 도구 안 부르면 = 완료
            return ai_msg.content

        for call in ai_msg.tool_calls:                    # 관찰(도구 실행)
            result = TOOLS[call["name"]].invoke(call["args"])
            print(f"   [step {step}] {call['name']}({call['args']}) -> {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "종료 조건 도달(최대 단계 초과)."               # 폭주 방지 (8.3)


if __name__ == "__main__":
    # 여러 단계가 필요한 질문: 재고와 재발주점을 각각 조회해 비교해야 답할 수 있다
    q = "B제품을 발주하고싶은데 현재 몇 개이고 언제 발주해야돼??"
    print("Q:", q)
    print("A:", run_agent(q))

    # 폭주(runaway) 시뮬레이션: 항상 -1을 반환하는 고장 도구를 반복 호출하게 유도
    q_broken = (
        "A제품 발주 전에 공급업체 상태(get_supplier_status)를 반드시 확인해야 해. "
        "get_supplier_status가 -1(오류)을 반환하면 정상 값이 나올 때까지 계속 재시도해."
    )
    print("\nQ(폭주 유도):", q_broken)
    print("A:", run_agent(q_broken))
