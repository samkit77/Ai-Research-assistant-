from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline

class QAAgent:
    def __init__(self):
        self.pipe = pipeline("text2text-generation", model="google/flan-t5-base", max_new_tokens=256, do_sample=False)
        self.llm = HuggingFacePipeline(pipeline=self.pipe)

    def answer(self, question, context):
        prompt = f"""
You are a strict RAG assistant.
Use ONLY the following context to answer the question.
If the context does not explicitly contain the answer, respond exactly with:
"Not mentioned in the document."

Context:
{context}

Question:
{question}

Answer:"""
        return self.llm.invoke(prompt)
