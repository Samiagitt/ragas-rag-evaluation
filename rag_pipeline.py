from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

PDF_Path="E:\Projects\RAGAS_evaluation\documents\sustainable_development.pdf"
EMBED_model="text-embedding-3-small"
LLM_model="gpt-5-mini"

def rag_chain():
    docs=PyPDFLoader(PDF_Path).load()
    chunks=RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150).split_documents(docs)
    embeddings=OpenAIEmbeddings(model=EMBED_model)
    vectorstore=Chroma.from_documents(chunks, embeddings, persist_directory="data/chroma_db")
    
    retriever=vectorstore.as_retriever(search_kwargs={"k":4})
    
    llm=ChatOpenAI(model=LLM_model, temperature=0 )
    
    prompt = ChatPromptTemplate.from_template(
        "Use only the context below to answer the question. "
        "If the context does not contain the answer, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}"
    )
    
    chain = prompt | llm
    
    return chain, retriever
    
    
    
