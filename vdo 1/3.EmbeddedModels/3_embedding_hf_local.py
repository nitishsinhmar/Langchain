from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

embedding = HuggingFaceEmbeddings(model_name='BAAI/bge-base-en-v1.5')

text = "delhi is the capital of india"

vector = embedding.embed_query(text)

print(str(vector))