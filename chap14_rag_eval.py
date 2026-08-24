# chap14_rag_eval.py — 14장: 미니 RAG 평가 하네스
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()

raw = """환불: 환불은 구매일로부터 14일 이내 가능하며 영수증이 필요합니다.
교환: 교환은 미개봉 상품에 한해 30일 이내 가능합니다.
배송: 결제 후 평균 2~3일 소요되며 도서산간은 하루 더 걸립니다."""
docs = [Document(page_content=raw, metadata={"source": "정책.pdf"})]
chunks = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=5,
                                        separators=["\n", ". ", " ", ""]).split_documents(docs)
store = FAISS.from_documents(chunks, GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
prompt = ChatPromptTemplate.from_template(
    "아래 [자료]만 근거로 답해. 없으면 '자료에 없음'.\n[자료]\n{context}\n[질문] {question}")

def build_rag(k, mode="vector"):
    vector = store.as_retriever(search_kwargs={"k": k})
    if mode == "hybrid":                       # 13장: BM25 + 벡터 앙상블
        bm25 = BM25Retriever.from_documents(chunks); bm25.k = k
        r = EnsembleRetriever(retrievers=[bm25, vector], weights=[0.4, 0.6])
    else:
        r = vector
    fmt = lambda d: "\n".join(x.page_content for x in d)
    chain = RunnableParallel(context=r | fmt, question=RunnablePassthrough()) | prompt | llm | StrOutputParser()
    return r, chain

# 손수 만든 작은 평가셋 (질문 → 정답에 꼭 들어가야 할 핵심)
EVAL = [
    ("환불 기한은?", "14일"), ("교환 조건은?", "미개봉"), ("배송은 며칠?", "2~3일"),
    ("환불할 때 필요한 서류는?", "영수증"),           # 문서에 있음
    ("도서산간 지역은 며칠 더 걸려?", "하루"),         # 문서에 있음
    ("포인트는 어떻게 적립돼?", "포인트"),             # 문서에 없음 — '자료에 없음' 응답이 정답
]

class Judge(BaseModel):
    faithful: bool = Field(description="답이 자료 근거에 충실한가")
    relevant: bool = Field(description="답이 질문에 제대로 답하는가")

judge_llm = llm.with_structured_output(Judge)

def evaluate(k: int, mode: str = "vector"):
    retriever, chain = build_rag(k, mode)
    hits = faith = rel = flips = 0
    for q, key in EVAL:
        ctx = "\n".join(d.page_content for d in retriever.invoke(q))
        got_key = key in ctx                                   # context precision(간이)
        ans = chain.invoke(q)
        judge_prompt = f"[질문]{q}\n[근거]{ctx}\n[답]{ans}\n채점해."
        v = judge_llm.invoke(judge_prompt)
        v2 = judge_llm.invoke(judge_prompt)    # 같은 입력을 한 번 더 채점 — 채점자의 한계(14장) 확인
        if (v.faithful, v.relevant) != (v2.faithful, v2.relevant):
            flips += 1
            print(f"  ⚠ 채점 흔들림: {q} → 1차=({v.faithful},{v.relevant}) 2차=({v2.faithful},{v2.relevant})")
        hits += got_key; faith += v.faithful; rel += v.relevant
    n = len(EVAL)
    print(f"k={k} mode={mode}: 문맥정확도 {hits/n:.2f} · 충실성 {faith/n:.2f} · 관련성 {rel/n:.2f} · 채점흔들림 {flips}/{n}")


if __name__ == "__main__":
    print("=== 개선 전후 비교 (k만 바꿈) ===")
    evaluate(k=1)     # 근거를 적게 → 문맥을 놓칠 수 있음
    evaluate(k=5)     # 근거를 넉넉히

    print("\n=== 13장 연결: 벡터-단독 vs 하이브리드 (같은 k) ===")
    evaluate(k=3, mode="vector")
    evaluate(k=3, mode="hybrid")
