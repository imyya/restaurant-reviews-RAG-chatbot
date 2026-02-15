"""Vector search here were gonna write the logic for embedding our documents
and then looking them up or vectorizing. its gonna be a DB hosted locally and based on chroma DB
and it will allow us to quickly look up relevant info that we can then pass to oiur model so it can give us more contextually relevant replies"""

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
db_location = './chroma_langchain_db'
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids=[]
    
    for i,row in df.iterrows():
        documents=[]
        ids=[]
        
        for i, row in df.iterrows():
            document = Document(
                page_content=row['Title'] + " "+ row["Review"],
                metadata = {"rating": row["Rating"], "date":row["Date"]},
                id=str(i)
            )
            ids.append(str(i)) #bc when we create the db were gonna need 2 separeate lists one for the documents and one for their ids iventho theyre included in the document above at id=str(i)
            documents.append(document)

vector_store= Chroma(
    collection_name="restaurant_reviews",
    persist_directory= db_location,
    embedding_function=embeddings
)
    
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    

retriever = vector_store.as_retriever(
    search_kwargs={"k":5} #number of reviews u want the llm to look up
)
