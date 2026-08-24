# chap09_rag_skeleton.py — 9장: RAG 세 박자의 뼈대 (검색은 원시적으로)
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

# 우리 '문서 저장소' (인덱싱 단계를 아주 단순화)
DOCS = [
    "환불은 구매일로부터 7일 이내에 가능합니다. 영수증이 필요합니다.",
    "교환은 미개봉 상품에 한해 30일 이내 가능합니다.",
    "배송은 결제 후 평균 2~3일 소요되며, 도서산간은 하루 더 걸립니다.",
]

DOCSLOL = [
    "환불은 구매일로부터 5일 이내에 가능합니다. 영수증이 필요합니다.",
    "낙상감지서비스를 운영하고있는 솔루션회사입니다.",
    "위치는 양재 시민의 숲역 근처 코스트코 양재점 맞은편에 있어요.",
]

def retrieve(question: str, k: int = 1) -> list[str]:
    """R: 질문 단어가 들어간 문서를 찾는다(원시적 검색 — 11장에서 벡터로 교체)."""
    scored = [(sum(w in doc for w in question.split()), doc) for doc in DOCSLOL]
    scored.sort(reverse=True)
    return [doc for score, doc in scored[:k] if score > 0]

prompt = ChatPromptTemplate.from_template(
    "아래 자료만을 근거로 한국어로 답해. 자료에 없으면 '자료에 없음'이라고 해. \n"
    "[자료]\n{context}\n\n[질문] {question}"          # A: 근거를 프롬프트에 끼운다
)
chain = prompt | llm | StrOutputParser()               # G: 근거로 답을 생성


def answer(question: str) -> str:
    docs = retrieve(question)
    context = "\n".join(docs) if docs else "(관련 자료 없음)"
    print(f"   [검색된 자료] {docs}")
    return chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    for q in ["환불 언제까지 돼?", "제품 색상이 마음에 안 들면?", "배송은 어떻게 돼?"]:
        print("Q:", q)
        print("A:", answer(q), "\n")
