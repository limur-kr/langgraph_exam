# chap01_first_call.py — 1장 전체 예제
# 실행:  .env에 OPENAI_API_KEY 넣고  →  python chap01_first_call.py
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage


def build_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """모델 준비 — 키가 없으면 시작하자마자 명확히 죽는다(1.1)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY .env에 없습니다.")
    return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=temperature, api_key=api_key)


def ask_once(llm, question: str) -> str:
    """가장 단순한 한 번 호출 — invoke 후 .content (1.1)."""
    return llm.invoke(question).content


def ask_with_role(llm, system_prompt: str, question: str) -> str:
    """역할(System)을 부여한 호출 (1.2)."""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    return llm.invoke(messages).content


def ask_streaming(llm, question: str) -> None:
    """긴 답은 흘려보내기 — stream (1.4)."""
    for chunk in llm.stream(question):
        print(chunk.content, end="", flush=True)
    print()
    # response = llm.invoke(question)
    # print(response.content)


if __name__ == "__main__":
    llm = build_llm(temperature=0.0)

    # print("── 1) 첫 호출 ──")
    # print(ask_once(llm, "한 문장으로 자기소개를 해줘."))

    # print("\n── 2) 역할 부여 ──")
    # analyst = ("너는 깐깐한 시니어 개발자야, 핵심만 짧게. "
    #            "답은 한국어 불릿 3개로, 근거 수치를 함께 제시해.")
    # print(ask_with_role(llm, analyst, "이번 주 불량률이 지난주보다 올랐어. 먼저 뭘 확인해야 할까?"))

    # print("\n── 3) 온도 비교 (창의적 질문) ──")
    # creative = build_llm(temperature=1.0)      # 온도만 올린 두 번째 모델 (1.3)
    # for i in range(3):
    #     print(f"[{i + 1}]", ask_once(creative, "사내 문서 검색 봇 이름 하나만 지어줘."))

    print("\n── 4) 스트리밍 ──")
    ask_streaming(llm, "LLM 애플리케이션이 보통 소프트웨어와 다른 점을 세 문장으로 설명해줘.")
