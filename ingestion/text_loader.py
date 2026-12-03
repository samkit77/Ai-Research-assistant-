from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def load_text(text):
    doc = [Document(page_content=text)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(doc)
