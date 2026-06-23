import os
from VectorBase import VectorStore
from Utils import ReadFiles


def build_or_load_vector(folder_name, vector_path, embedding):
    if os.path.exists(vector_path):
        print('加载本地向量数据库...')
        vector = VectorStore([])
        vector.load_vector(vector_path)
    else:
        print('生成新的向量数据库...')
        docs = ReadFiles(folder_name).get_content(max_token_len=600, cover_content=150)
        vector = VectorStore(docs)
        vector.get_vector(EmbeddingModel=embedding)
        vector.persist(path=vector_path)
    return vector
