import os
from datetime import datetime
from Generate import generate_rag_test_files
from VectorBase import VectorStore
from Utils import ReadFiles
from Embeddings import SentenceEmbedding
from Safety.SafeRetriever import SafeRetriever

# 统一 LLM 接口
from LLM.BaseLLM import BaseLLM
from LLM.DeepSeekGPU import DeepSeekGPU
from LLM.LiteModel import LiteModel

def main():
    # 生成测试文件
    folder_name = generate_rag_test_files()
    
    # 向量存储路径
    vector_path = 'storage'
    
    # 初始化嵌入模型
    embedding = SentenceEmbedding()
    safety_checker = SafetyChecker(embedding)
    
    # 智能加载向量存储：存在则加载，否则生成并持久化
    if os.path.exists(vector_path):
        print("加载本地向量数据库...")
        vector = VectorStore([])  # 空文档初始化，后续加载本地数据
        vector.load_vector(vector_path)
    else:
        print("生成新的向量数据库...")
        # 读取并分割文档
        docs = ReadFiles(folder_name).get_content(max_token_len=600, cover_content=150)
        vector = VectorStore(docs)
        # 生成并持久化向量
        vector.get_vector(EmbeddingModel=embedding)
        vector.persist(path=vector_path)
    
    # 初始化对话模型（可自由替换 DeepSeekCPU 或 LiteModel）
    chat_model = DeepSeekGPU()  # <- 可改成 LiteModel() 替换
    print(f"已使用模型: {chat_model.__class__.__name__}")
    
    # 初始化对话历史（加入时间戳）
    chat_history: list[dict] = []

    # 待处理的问题列表
    questions = [
        "HelloWorld公司三线城市住宿上限是多少？",
        "HelloWorld公司差旅报销在出差结束后20天提交，有什么后果？",
    ]
    
    # 依次处理每个问题
    for idx, question in enumerate(questions, 1):
        print(f"\n===== 问题 {idx} =====")

        # 使用 MMR 检索上下文，传入历史记录
        safe_retriever = SafeRetriever(vector, embedding)

        content = safe_retriever.query(
            question,
            k=3,
            fetch_k=10
        )

        # 调用统一 LLM 接口生成回答
        response = chat_model.generate(prompt=question, history=chat_history, content=content)
        # 安全检测
        result = safety_checker.check(response)

        print("安全等级:", result["level"])

        if not result["safe"]:
            response = "该回答涉及高风险内容，已被系统拦截。"
        print(f"AI: {response}")

        # 更新时间戳并更新对话历史
        now = datetime.now()
        chat_history.append({"role": "user", "content": question, "time": now})
        chat_history.append({"role": "assistant", "content": response, "time": now})

if __name__ == "__main__":
    main()