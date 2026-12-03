class RetrieverAgent:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":3})

    def retrieve(self, query):
        docs = self.retriever.invoke(query)
        return "\n".join([doc.page_content for doc in docs])
