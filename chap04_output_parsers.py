# chap04_output_parsers.py — 4장 전체 예제
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

def build_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """모델 준비 — 키가 없으면 시작하자마자 명확히 죽는다(1.1)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY .env에 없습니다.")
    return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=temperature, api_key=api_key)

llm = build_llm(temperature=0.0)


# (A) 허술한 방식 — 문자열을 float로 억지 변환 (4.3)
str_chain = (
    ChatPromptTemplate.from_template(
        "1부터 10까지 난이도 점수만 숫자로 답해.\n제목: {title}\n내용: {content}"
    )
    | llm
    | StrOutputParser()
    # | int
)


def score_fragile(title: str, content: str) -> float:
# def score_fragile(title: str, content: str) -> int:
    try:
        return float(str_chain.invoke({"title": title, "content": content}).strip())
        # return str_chain.invoke({"title": title, "content": content})
    except ValueError:
        return 0.0                       # 파싱 실패 = 탈락 (좋은 기사도 버려질 수 있다)
        # return 0                       # 파싱 실패 = 탈락 (좋은 기사도 버려질 수 있다)


# (B) 정석 — Pydantic으로 형식 강제 (4.5)
class Relevance(BaseModel):
    score: float = Field(description="0.0~1.0 사이 관련성 점수", ge=0.0, le=1.0)
    reason: str = Field(description="점수를 매긴 한 줄 이유")
    is_relevant: bool = Field(description="score가 0.7 이상이면 True")


robust_chain = (
    ChatPromptTemplate.from_template(
        "너는 AI 엔지니어를 위한 에디터야. 기사의 관련성을 평가해.\n제목: {title}\n내용: {content}"
    )
    | llm.with_structured_output(Relevance)
)


def score_robust(title: str, content: str) -> Relevance:
    try:
        return robust_chain.invoke({"title": title, "content": content})
    except Exception as e:               # 형식을 강제해도 100%는 없다 — 안전벨트 (4.7)
        print(f"[경고] 평가 실패: {e}")
        return Relevance(score=0.0, reason="평가 실패", is_relevant=False)


# (C) 연습 — score를 int로: with_structured_output → result.score (4.5 응용)
class SimpleScore(BaseModel):
    score: int = Field(description="1~10 사이 난이도 점수", ge=1, le=10)
    reason: str = Field(description="점수를 매긴 한 줄 이유")
    hard: bool = Field(description="score가 7 이상이면 True")


simple_chain = (
    ChatPromptTemplate.from_template(
        "1부터 10까지 난이도 점수를 매겨줘.\n제목: {title}\n내용: {content}"
    )
    | llm.with_structured_output(SimpleScore)
)


def score_simple(title: str, content: str) -> SimpleScore:
    try:
        return simple_chain.invoke({"title": title, "content": content})
    except Exception as e:
        print(f"[경고] 평가 실패: {e}")
        return SimpleScore(score=1, reason="평가 실패", hard=False)


if __name__ == "__main__":
    title = "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
    content = "새로운 선택적 상태공간 모델로 트랜스포머 대비 추론 속도를 크게 개선했다."

    print("── (A) 허술한 방식 ──")
    print("score =", score_fragile(title, content))

    print("\n── (B) 정석: 구조화 출력 ──")
    r = score_robust(title, content)
    print(f"score={r.score}  is_relevant={r.is_relevant}  reason={r.reason}")

    print("\n── (C) 연습: score를 int로 ──")
    r2 = score_simple(title, content)
    print(f"score={r2.score} ({type(r2.score).__name__})  hard={r2.hard}  reason={r2.reason}")

    print("\n── (참고) JsonOutputParser — 중괄호는 {{ }}로 이스케이프 (4.4) ──")
    json_chain = (
        ChatPromptTemplate.from_template(
            '기사 관련성을 평가해. 아래 JSON으로만 답해.\n'
            '{{"score": 0.0~1.0 사이 숫자, "reason": "한 줄 이유"}}\n'
            '제목: {title}\n내용: {content}'
        )
        | llm
        | JsonOutputParser()
    )
    print(json_chain.invoke({"title": title, "content": content}))
