# chap03_lcel_chain.py — 3장 전체 예제
import os
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def build_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """모델 준비 — 키가 없으면 시작하자마자 명확히 죽는다(1.1)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY .env에 없습니다.")
    return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=temperature, api_key=api_key)

prompt = ChatPromptTemplate.from_template("다음 문장을 {tone}로 번역해서 다시 써줘: {sentence}")
llm = build_llm(temperature=0.0)
chain = prompt | llm | StrOutputParser()          # 세 부품을 한 관으로 (3.2)

def run_chain(inputs):
    filled = prompt.invoke(inputs)         # 1) 서식 채우고
    ai_message = llm.invoke(filled)        # 2) 모델 부르고
    text = ai_message.content              # 3) 텍스트 뽑고
    return text

result = run_chain({"tone": "정중한", "sentence": "당신의 눈에 눈물을 흘리게해서 미안합니다."})


if __name__ == "__main__":
    # print("── 1) invoke (한 번 실행) ──")
    # print(chain.invoke({"tone": "영어", "sentence": "빨리 확인 좀 해줘"}))

    # print("\n── 2) stream (코드 안 고치고 공짜 스트리밍) ──")
    # for chunk in chain.stream({"tone": "영어", "sentence": "회의 시간이 오후 3시로 바뀌었어"}):
    #     print(chunk, end="", flush=True)
    # print()

    # print("\n── 3) batch (여러 입력 한 번에) ──")
    # inputs = [
    #     {"tone": "정중한", "sentence": "확인 좀"},
    #     {"tone": "단호한", "sentence": "마감 지켜줘"},
    #     {"tone": "다정한", "sentence": "수고했어"},
    # ]
    # for r in chain.batch(inputs):
    #     print("-", r)

    # print("\n── 4) 관 자르기 (중간 산출물 디버깅) ──")
    # args = {"tone": "정중한", "sentence": "빨리 확인 좀 해줘"}
    # print("[프롬프트까지]   ", prompt.invoke(args))
    # mid = (prompt | llm).invoke(args)             # 파서 없이 모델까지만
    # print("[모델까지, 파싱 전]", type(mid).__name__, "->", mid.content)

    print("\n── 5) 스트리밍 추가 비용: run_chain(함수) vs chain(LCEL) ──")
    stream_args = {"tone": "영어", "sentence": "오늘 날씨 어때"}

    # 함수형: 기존 run_chain은 llm.invoke()라서 스트리밍이 안 됨.
    # → 스트리밍을 넣으려면 내부를 llm.stream() 루프로, return을 yield로,
    #   호출부도 for 루프로 손대야 하는 "새 함수"가 필요하다.
    def run_chain_stream(inputs):
        filled = prompt.invoke(inputs)
        for chunk in llm.stream(filled):       # invoke -> stream
            yield chunk.content                # return -> yield

    print("[함수형, 기존 run_chain]      ", run_chain(stream_args))
    print("[함수형, 스트리밍판] ", end="")
    for piece in run_chain_stream(stream_args):  # 호출부도 for로 변경
        print(piece, end="", flush=True)
    print()

    # LCEL: chain 정의는 그대로, 호출부만 invoke -> stream
    print("[LCEL, invoke]", chain.invoke(stream_args))
    print("[LCEL, stream]", end=" ")
    for chunk in chain.stream(stream_args):    # 정의(17~19줄) 무수정
        print(chunk, end="", flush=True)
    print()

