# chap10_chunking.py — 10장: 청킹 실험
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

raw = """환불 규정. 환불은 구매일로부터 14일 이내에 가능합니다. 영수증이 반드시 필요합니다.
교환 규정. 교환은 미개봉 상품에 한해 30일 이내 가능합니다. 색상 변경도 교환으로 처리됩니다.
배송 안내. 배송은 결제 후 평균 2~3일 소요됩니다. 도서산간 지역은 하루가 더 걸립니다.
회원 등급. 연간 100만원 이상 구매 시 VIP로 승급되며, 무료 반품 혜택이 제공됩니다."""

# 로더가 있었다면 이 Document를 로더가 만들어 준다 (10.2)
docs = [Document(page_content=raw, metadata={"source": "정책.txt", "doc_type": "사내규정"})]


def show(chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n", ". ", " ", ""],       # 큰 단위부터 자르기 (10.4)
    )
    chunks = splitter.split_documents(docs)
    print(f"\n=== chunk_size={chunk_size}, overlap={chunk_overlap} → {len(chunks)}개 ===")
    for i, c in enumerate(chunks):
        c.metadata["index"] = i
        print(f"[{i}] ({len(c.page_content)}자) {c.page_content.strip()[:60]}...")
        print(f"     meta={c.metadata}")


if __name__ == "__main__":
    # show(chunk_size=40, chunk_overlap=0)     # 너무 작게 — 문맥 부족
    show(chunk_size=80, chunk_overlap=30)    # 적당히 — 항목별로 깔끔
    # show(chunk_size=500, chunk_overlap=0)    # 너무 크게 — 통짜
