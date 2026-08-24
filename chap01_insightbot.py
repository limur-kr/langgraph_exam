from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.1)

prompt = ChatPromptTemplate.from_template(
    """다음 AI 논문을 한국어로 아래 형식에 맞춰 요약해줘.

    **배경(Problem):** [풀려는 문제]
    **방법론(Method):** [핵심 기술 접근]
    **결과(Result):** [주요 성능·정량 결과]

    제목: {title}
    초록: {content}
    """
)

chain = prompt | llm | StrOutputParser()   # 프롬프트 → 모델 → 텍스트만 뽑기
summary = chain.invoke({"title": 제목, "content": 초록})
print(summary)


##########################################################################
# 외부망: 상용 모델
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 폐쇄망: 사내/로컬 모델로 교체 — 아래 체인·그래프 코드는 손 안 댐
# from langchain_community.chat_models import ChatOllama
# llm = ChatOllama(model="qwen2.5")

# chain = prompt | llm | parser   # 이 줄은 모델이 뭐든 그대로 돈다
##########################################################################
##########################################################################
# 그림도 넣을 수 있다 — 멀티모달
# from langchain_core.messages import HumanMessage

# message = HumanMessage(content=[
#     {"type": "text", "text": "이 그래프에서 이상치가 있는 구간을 짚어줘."},
#     {"type": "image_url", "image_url": {"url": "data:image/png;base64,<이미지데이터>"}},
# ])
# answer = llm.invoke([message])