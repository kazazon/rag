# Embeddings.py
from typing import List
import numpy as np

class BaseEmbeddings:
    """
    嵌入模型的基类，定义了所有嵌入模型应实现的基本接口
    作为抽象基类，不能直接实例化，需通过子类实现具体功能
    """
    def __init__(self, path: str) -> None:
        """
        初始化嵌入基类，存储模型或数据的路径
        
        Args:
            path (str): 模型或数据的路径，可以是本地路径或远程仓库地址
        """
        self.path = path  # 存储模型路径供后续使用
    
    def get_embedding(self, text: str) -> List[float]:
        """
        获取文本的嵌入向量表示的抽象方法
        子类必须实现此方法以提供具体的嵌入计算逻辑
        
        Args:
            text (str): 需要转换为嵌入向量的输入文本
            
        Returns:
            List[float]: 文本对应的嵌入向量，以浮点数列表形式返回
            
        Raises:
            NotImplementedError: 如果子类未实现此方法则会抛出此异常
        """
        # 抛出未实现异常，强制子类实现该方法
        raise NotImplementedError
    
    @classmethod
    def cosine_similarity(cls, vector1: List[float], vector2: List[float]) -> float:
        """
        计算两个向量之间的余弦相似度
        余弦相似度是衡量两个向量方向相似性的指标，值越接近1表示方向越相似
        
        Args:
            vector1 (List[float]): 第一个向量
            vector2 (List[float]): 第二个向量
            
        Returns:
            float: 两个向量的余弦相似度，范围在[-1, 1]之间
                  1表示完全相似，-1表示完全相反，0表示正交
        """
        # 将输入的Python列表转换为numpy数组，并指定数据类型为float32以节省内存
        v1 = np.array(vector1, dtype=np.float32)
        v2 = np.array(vector2, dtype=np.float32)

        # 检查向量中是否包含无穷大或NaN值，这些值会导致计算错误
        if not np.all(np.isfinite(v1)) or not np.all(np.isfinite(v2)):
            return 0.0  # 存在无效值时返回0表示无相似性

        # 计算两个向量的点积（内积）
        dot_product = np.dot(v1, v2)
        # 计算每个向量的L2范数（欧几里得长度）
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        # 计算两个向量范数的乘积作为分母
        magnitude = norm_v1 * norm_v2
        # 处理分母为0的特殊情况（避免除以零错误）
        if magnitude == 0:
            return 0.0  # 零向量之间的相似度定义为0
            
        # 返回余弦相似度：点积除以范数乘积
        return dot_product / magnitude
    
class SentenceEmbedding(BaseEmbeddings):
    """
    基于Sentence-BERT的句子嵌入实现类
    继承自BaseEmbeddings，实现了具体的句子嵌入计算功能
    """
    def __init__(self, path: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """
        初始化SentenceEmbedding实例，加载指定的句子嵌入模型
        
        Args:
            path (str, optional): 模型路径，默认为预训练模型"sentence-transformers/all-MiniLM-L6-v2"
                                 可以是modelscope模型仓库名称或本地模型路径
        """
        # 调用父类的初始化方法，存储模型路径
        super().__init__(path)
        try:
            from sentence_transformers import SentenceTransformer
            # 利用modelscope加速下载
            from modelscope import snapshot_download
            
            model_name = path  # 模型名称/路径
            # 从模型仓库下载模型到本地（如果本地已存在则直接使用）
            model_dir = snapshot_download(model_name)
            # 初始化SentenceTransformer模型实例
            self.model = SentenceTransformer(model_dir, device="cuda")
        except Exception as e:
            # 捕获所有可能的异常并包装为运行时错误，提供更明确的错误信息
            raise RuntimeError(f"加载SentenceTransformer模型失败: {str(e)}")

    def get_embedding(self, text: str) -> List[float]:
        """
        实现父类的抽象方法，获取文本的嵌入向量
        
        Args:
            text (str): 需要转换为嵌入向量的输入文本
            
        Returns:
            List[float]: 文本对应的嵌入向量，以浮点数列表形式返回
        """
        # 文本预处理：将换行符替换为空格，避免模型处理换行符可能带来的问题
        text = text.replace("\n", " ")
        # 使用加载的模型对文本进行编码，获取嵌入向量（numpy数组格式）
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding.tolist()

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        #批量 embedding（GPU加速关键）#
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

# 当脚本作为主程序运行时执行以下代码
if __name__ == "__main__":
    # 创建SentenceEmbedding实例，使用默认模型
    embedding = SentenceEmbedding()

    # 定义测试文本
    text = "这是一个测试文本"
    # 获取文本的嵌入向量
    vectors = embedding.get_embedding(text)

    # 打印嵌入向量的维度和前10个元素，验证功能是否正常
    print(f"嵌入向量维度: {len(vectors)}")
    print(f"嵌入向量示例: {vectors[:10]}...")
