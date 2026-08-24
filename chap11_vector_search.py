# chap11_vector_search.py — 11장: 의미 검색
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

raw = """환불 규정: 환불은 구매일로부터 14일 이내에 가능하며 영수증이 필요합니다.
교환 규정: 교환은 미개봉 상품에 한해 30일 이내 가능합니다.
배송 안내: 배송은 결제 후 평균 2~3일 소요됩니다.
회원 등급: 연간 100만원 이상 구매 시 VIP로 승급되며 무료 반품 혜택이 있습니다.
오류코드 MES-4471은 센서 이상"""

# 인덱싱 단계 (10~11장)
# docs = [Document(page_content=raw, metadata={"source": "정책.txt"})]
# chunks = RecursiveCharacterTextSplitter(
#     chunk_size=60, chunk_overlap=10, separators=["\n", ". ", " ", ""]
# ).split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
# store = FAISS.from_documents(chunks, embeddings)   # 임베딩 + 저장 (11.3)
# store.save_local("idx")


def search(query: str, k: int = 2):
    print(f"\nQ: {query}")
    for doc, score in store.similarity_search_with_score(query, k=k):
        print(f"  (거리 {score:.3f}) {doc.page_content.strip()}")


if __name__ == "__main__":
    # 인덱싱을 새로 안 하고 저장된 걸 불러와서 확인
    loaded_store = FAISS.load_local("idx", embeddings, allow_dangerous_deserialization=True)
    store = loaded_store     # 이후 search()가 이 store를 쓰게 됨
    search("돈으로 돌려받고싶어")     # '환불'이란 단어가 없는데 환불 규정이 나온다
    search("색깔이 마음에 안 들어")           # 교환 규정으로 연결
    search("MES-4471이 뭐야?")                   # 회원 등급
