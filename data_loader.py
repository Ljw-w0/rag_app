import os
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader, 
    PyPDFLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
)

class DataLoader:
    @staticmethod
    def load_documents(file) -> list[Document]:
        if not os.path.exists(file):
            raise FileNotFoundError(f"The file {file} does not exist.")
        
        _, extension = os.path.splitext(file)
        extension = extension.lower()

        if extension == '.txt':
            loader = TextLoader(file, encoding='utf-8')
        elif extension == '.pdf':
            loader = PyPDFLoader(file)
        elif extension == '.csv':
            loader = CSVLoader(file)
        elif extension in ['.doc', '.docx']:
            loader = UnstructuredWordDocumentLoader(file)
        else:
            raise ValueError("Unsupported file format")
        
        documents = loader.load()
        return documents

    @staticmethod
    def format_documents(documents: list[Document]) -> str:
        return "\n\n".join([doc.page_content for doc in documents])