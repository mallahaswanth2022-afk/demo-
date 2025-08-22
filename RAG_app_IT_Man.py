import streamlit as st
#from pdfminer.high_level import extract_text
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

import tempfile
import os
import httpx

import tiktoken
import requests
from functools import partial
requests.get = partial(requests.get, verify=False)
tiktoken_cache_dir = "./token"

#os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

os.environ["TIKTOKEN_CACHE_DIR"] = r"C:\Team1\tiktoken_data"

client = httpx.Client(verify=False)

llm = ChatOpenAI(base_url="https://genailab.tcs.in", model="azure_ai/genailab-maas-DeepSeek-V3-0324",api_key="sk-txZzvBP4X_9qbsWLyw7CDQ",http_client=client)
embedding_model = OpenAIEmbeddings(base_url="https://genailab.tcs.in", model="azure/genailab-maas-text-embedding-3-large", api_key="sk-txZzvBP4X_9qbsWLyw7CDQ", http_client=client)

st.set_page_config(page_title="aiResolver: IT Services Incident Management")
st.title("aiResolver")
file_path = "C:/Team1/Incident.csv"
#runnbook

df = pd.read_csv(file_path, on_bad_lines="skip")
row_texts = df.astype(str).apply(lambda row: " ".join(row.values), axis=1).tolist()
full_text = "\n".join(row_texts)

file_path1 = "C:/Team1/runbook.csv"
df1 = pd.read_csv(file_path1, on_bad_lines="skip")
row_texts1 = df1.astype(str).apply(lambda row: " ".join(row.values), axis=1).tolist()
full_text1 = "\n".join(row_texts1)


full_text = full_text+full_text1
#COMBINE DB
text_splitter = RecursiveCharacterTextSplitter(chunk_size =1000, chunk_overlap=200)
chunks = text_splitter.split_text(full_text)


#with st.spinner("Indexing document..."):
vectordb = Chroma.from_texts(chunks, embedding_model, persist_directory="./chroma_index")
vectordb.persist = vectordb.as_retriever (search_type = "similarity", search_kwargs={"k":5})
retriever = vectordb.as_retriever()
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever = retriever,
    return_source_documents = True
)
#summary_prompt = "Please summarize this document based on the key topics"
user_input = st.text_area("Enter your Incident Description:", height=68)

if user_input:
    with st.spinner("Running RAG..."):
        result = rag_chain.invoke({"query": user_input})
    st.subheader("Response")
    st.write(result["result"])

    # Optional: show source chunks
    with st.expander("Sources"):
        for doc in result["source_documents"]:
            st.markdown(f"**Snippet:** {doc.page_content[:300]}...")
