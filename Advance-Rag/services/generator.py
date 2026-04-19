from langchain_core.prompts import ChatPromptTemplate
from app.core.embeddings import get_llm

llm = get_llm()

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the context. If not found, say 'I don't know'."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def generate_answer(question, docs):
    context = "\n\n".join([d.page_content for d in docs])

    chain = prompt | llm
    res = chain.invoke({
        "question": question,
        "context": context
    })

    return res.content