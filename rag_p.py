import os
from data_loader import DataLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

class RAGProcessor:
    def __init__(self, llm, embeddings, text_splitter):
        self.llm = llm
        self.embeddings = embeddings
        self.vectorstore = None
        self.text_splitter = text_splitter
        self.data_loader = DataLoader()

    def process_file(self, file) -> None:
        documents = self.data_loader.load_documents(file)

        for doc in documents:
            doc.metadata['source'] = os.path.basename(file)

        splits = self.text_splitter.split_documents(documents)
        self.vectorstore = FAISS.from_documents(splits, self.embeddings)

    def query(self, question: str) -> str:
        # print("Debug:", self.vectorstore)
        # print("Debug:", type(self.vectorstore))

        if self.vectorstore is None:
            raise ValueError("The vector store is not initialized. Please process a document first.")
        
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(question)

        context = self.data_loader.format_documents(docs)

        prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful assistant. You answer the question ONLY based on the context provided.
            If the context does not contain the answer, respond with "I don't know".
            '''
            Context: {context}

            Question: {question}

            Answer:
            '''
            """
        )

        chain = (prompt | self.llm)

        answer = chain.invoke({"context": context, "question": question})
        return answer.content
