import hashlib
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True}
)

vectorstore = Chroma(
    collection_name='medical_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)

def generated_id(docs):
    return [
        hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs
    ]


def read_pdf_file(file_name):
    docs = []
    reader = PdfReader(file_name)

    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '',
                       metadata={'source': file_name, 'page': i})
        docs.append(doc)

    return docs


def main():
    docs = read_pdf_file('symptoms.pdf')

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=110,
        chunk_overlap=10
    )

    chunks = splitter.split_documents(docs)

    ids = generated_id(chunks)

    print(ids[0])

    vectorstore.add_documents(chunks, ids=ids)

    all_docs = vectorstore.get()

    print(len(all_docs['documents']))
    print(all_docs['documents'][0])

if __name__ == '__main__':
    main()
