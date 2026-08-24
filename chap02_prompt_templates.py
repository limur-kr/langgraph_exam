import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


def build_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """모델 준비 — 키가 없으면 시작하자마자 명확히 죽는다(1.1)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY .env에 없습니다.")
    return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=temperature, api_key=api_key)

# (1) 단순 서식 — 빈칸 둘 (2.2)
rewrite = ChatPromptTemplate.from_template("{n}살 아이에게 {topic}을 한 문단으로 설명해줘")

# (2) 역할 분리 서식 — system(고정)과 human(가변)을 나눈다 (2.3)
analyst = ChatPromptTemplate.from_messages([
    ("system", "너는 깐깐한 상담원이야. 답은 한국어 불릿 3개로, 근거 수치를 함께 제시해."),
    ("human", "{question}"),
])

# (3) 자료 종류에 따라 서식을 고른다 — 분기는 파이썬에게 (2.4, 2.5)
paper_prompt = ChatPromptTemplate.from_template(
    "다음 논문을 한국어로 요약해.\n**요점:** ...\n**근거:** ...\n**다음 행동:** ...\n제목: {title}\n초록: {content}"
)
news_prompt = ChatPromptTemplate.from_template(
    "다음 뉴스를 한국어 3줄 불릿으로 요약해. 사실 위주.\n제목: {title}\n내용: {content}"
)


def build_summary_prompt(source: str):
    return paper_prompt if source == "arxiv" else news_prompt


# (4) few-shot 분류 서식 — 정답 예시 2개를 보여 준다 (2.6)
classifier = ChatPromptTemplate.from_messages([
    ("system", "고객 문의를 [긴급]/[일반]으로 분류해. 라벨만 출력해."),
    ("human", "환불이 안 됐는데 카드값은 빠져나갔어요!"),
    ("ai", "[긴급]"),
    ("human", "영업시간이 어떻게 되나요?"),
    ("ai", "[일반]"),
    ("human", "{question}"),
])


if __name__ == "__main__":
    llm = build_llm(temperature=0.0)

    print("── 1) 단순 서식 ──")
    filled = rewrite.invoke({"n": "20", "topic": "바나나"})
    print(llm.invoke(filled).content)

    print("\n── 2) 역할 분리 ──")
    print(llm.invoke(analyst.invoke({"question": "이번 주 환불건수가 왜 올랐을까?"})).content)

    print("\n── 3) 자료 종류별 서식 선택 ──")
    article = {"source": "news", "title": "이재용형·최태원형, 지금 주식 그냥 조정이지? 물어보니… '총수 단톡방' 밈 화제", "content": "연일 급등과 급락을 반복하는 국내 증시의 높은 변동성이 개인투자자들의 심리를 '집단적 '밈(meme)' 형태로 분출시키고 있다. 국내 기업 총수들이 등장하는 가상의 단체대화방부터 주가 급락을 풍자한 전래동화까지, 웃기면서도 슬픈 자조적 콘텐츠들이 불안감을 버텨내는 개인투자자들 사이에서 폭발적인 공감을 얻고 있다."}
    prompt = build_summary_prompt(article["source"])
    print(llm.invoke(prompt.invoke({"title": article["title"], "content": article["content"]})).content)

    print("\n── 4) few-shot 분류 ──")
    for q in ["결제했는데 주문이 취소됐어요, 급해요!", "배송 조회는 어디서 하나요?"]:
        print(q, "->", llm.invoke(classifier.invoke({"question": q})).content)