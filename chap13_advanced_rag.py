# chap13_advanced_rag.py — 13장: 하이브리드 검색으로 기본 RAG 강화
from dotenv import load_dotenv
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

raw = """환불 규정: 환불은 구매일로부터 14일 이내 가능하며 영수증이 필요합니다.
교환 규정: 교환은 미개봉 상품에 한해 30일 이내 가능합니다.
오류코드 MES-4471: 온도 센서 통신 이상. 케이블 점검 후 재기동이 필요합니다.
오류코드 MES-2213: 바코드 스캐너 미인식. 렌즈 청소 후 재시도합니다."""
docs = [Document(page_content=raw, metadata={"source": "운영매뉴얼.pdf"})]
chunks = RecursiveCharacterTextSplitter(
    chunk_size=60, chunk_overlap=10, separators=["\n", ". ", " ", ""]
).split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = FAISS.from_documents(chunks, embeddings)

# --- 하이브리드 리트리버 (13.2) ---
bm25 = BM25Retriever.from_documents(chunks); bm25.k = 2       # 코드·고유명사에 강함
vector = store.as_retriever(search_kwargs={"k": 2})           # 뜻에 강함
hybrid = EnsembleRetriever(retrievers=[bm25, vector], weights=[0.4, 0.6])

# --- 12장 체인에서 retriever만 hybrid로 교체 (뒤는 그대로!) ---
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
prompt = ChatPromptTemplate.from_template(
    "아래 [자료]만을 근거로 한국어로 짧게 답해. 없으면 '자료에 없음'.\n[자료]\n{context}\n\n[질문] {question}"
)
def format_docs(d): return "\n".join(x.page_content for x in d)
rag = (RunnableParallel(context=hybrid | format_docs, question=RunnablePassthrough())
       | prompt | llm | StrOutputParser())


def compare(question: str):
    print(f"\nQ: {question}")
    print("  [벡터만]   ", [d.page_content[:25] for d in vector.invoke(question)])
    print("  [하이브리드]", [d.page_content[:25] for d in hybrid.invoke(question)])
    print("  A:", rag.invoke(question))


def expand_query(question: str, n: int = 3) -> list[str]:
    """멀티쿼리 흉내: 같은 질문을 LLM으로 n개의 다른 표현으로 늘린다."""
    resp = llm.invoke(
        f"다음 질문을 같은 의미의 다른 한국어 표현 {n}개로 바꿔줘. "
        f"번호나 설명 없이 한 줄에 한 문장씩만 출력해.\n질문: {question}"
    )
    content = resp.content
    if isinstance(content, list):          # content가 블록 리스트로 오는 경우 대비
        content = "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return [line.strip() for line in content.splitlines() if line.strip()][:n]


def multi_query_search(question: str):
    queries = expand_query(question)
    print(f"  [확장된 질문들] {queries}")
    seen, merged = set(), []
    for q in queries:
        for d in hybrid.invoke(q):
            if d.page_content not in seen:      # 중복 제거하며 합치기
                seen.add(d.page_content)
                merged.append(d)
    return merged


if __name__ == "__main__":
    compare("MES-4471 뜨는데 어떻게 해?")     # 코드 매칭 — 하이브리드가 유리
    compare("돈 돌려받는 기한은?")             # 의미 매칭 — 벡터가 유리
    compare("환불돼?")
    docs = multi_query_search("환불돼?")
    print("  [멀티쿼리 결과]", [d.page_content[:25] for d in docs])
