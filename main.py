from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
model = OllamaLLM(model="tinyllama:latest")
template = """
You are an expert in answering questions about a pizza restaurant.
Here are some relevant reviews:{reviews}
Here is the question to answer:{question}"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model #passes the prompt to the model then store it in chain

while True:
    print("\n\n-------------------------------------")
    question = input("Ask you question (q to quit):")
    if question=="q":
        break
    reviews = retriever.invoke(question) #this will pass the question to the retriever which will embed it then go to the db and perform a similarity algorithmic search and pick the 5 most similar reviews to the question
    result = chain.invoke({
    "reviews":reviews,
    "question":question
    })
    print(result)
 