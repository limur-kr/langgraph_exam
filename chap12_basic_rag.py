# chap12_basic_rag.py — 12장: 완성된 기본 RAG
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()

# --- 인덱싱 (10~11장) ---
raw = """환불 규정: 환불은 구매일로부터 14일 이내에 가능하며 영수증이 필요합니다.
교환 규정: 교환은 미개봉 상품에 한해 30일 이내 가능하며, 색상 변경도 교환입니다.
회원 등급: 연간 100만원 이상 구매 시 VIP로 승급되며 무료 반품 혜택이 있습니다."""
raw_post = """배송 방법: 택배사를 통한 일반 배송과 당일 배송 중 선택할 수 있습니다.
배송비: 3만원 이상 구매 시 무료, 미만이면 3천원의 배송비가 부과됩니다.
배송 조회: 결제 완료 후 발급되는 운송장 번호로 배송 현황을 조회할 수 있습니다.
배송 지연: 천재지변이나 도서산간 지역은 평균 2~3일보다 1~2일 더 소요될 수 있습니다."""
docs = [
    Document(page_content=raw, metadata={"source": "고객정책.pdf"}),
    Document(page_content=raw_post, metadata={"source": "배송정책.pdf"}),
]
chunks = RecursiveCharacterTextSplitter(
    chunk_size=60, chunk_overlap=10, separators=["\n", ". ", " ", ""]
).split_documents(docs)

store = FAISS.from_documents(chunks, GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))
retriever = store.as_retriever(search_kwargs={"k": 4})     # 리트리버 (12.1)

# --- 런타임 RAG 체인 (12.2~12.3) ---
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
prompt = ChatPromptTemplate.from_template(
    "아래 [자료]만을 근거로 한국어로 짧게 답해. 없으면 '자료에서 확인되지 않습니다'라고 해.\n"
    "[자료]\n{context}\n\n[질문] {question}"
)

def format_docs(docs):
    return "\n".join(d.page_content for d in docs)

rag_chain = (
    RunnableParallel(context=retriever | format_docs, question=RunnablePassthrough())
    | prompt | llm | StrOutputParser()
)


def answer_with_sources(question: str):
    docs = retriever.invoke(question)
    ans = rag_chain.invoke(question)
    sources = sorted({d.metadata.get("source") for d in docs})
    return ans, sources


if __name__ == "__main__":
    for q in ["돈 언제까지 돌려받을 수 있어?", "색깔이 마음에 안 들면?", "VIP 조건이 뭐야?", "쿠폰은 어디서 받아?", "배송비는 얼마야?", "배송시간은 얼마나 걸려?"]:
        ans, src = answer_with_sources(q)
        print(f"Q: {q}\nA: {ans}\n   출처: {src}\n")
