# Utils.py
import os
import json
import tiktoken  # 导入tiktoken库，用于计算文本的token数量

# 初始化编码器，使用cl100k_base编码方式
enc = tiktoken.get_encoding("cl100k_base")

class ReadFiles:
    """
    读取指定目录下的文本文件，并根据token长度进行分块处理的类
    主要用于将长文本分割为适合大语言模型处理的小块
    """

    def __init__(self, path: str) -> None:
        """
        初始化ReadFiles实例
        :param path: 目标文件夹路径，用于读取其中的文本文件
        """
        self._path = path  # 存储目标文件夹路径
        self.file_list = self.get_files()  # 获取文件夹中所有符合条件的文件路径列表

    def get_files(self):
        """
        遍历指定文件夹及其子文件夹，收集所有.txt后缀的文件路径
        :return: 包含所有txt文件绝对路径的列表
        """
        file_list = []
        # os.walk递归遍历文件夹：返回当前路径、子文件夹列表、文件列表
        for filepath, dirnames, filenames in os.walk(self._path):
            for filename in filenames:
                # 筛选出后缀为.txt的文件
                if filename.endswith(".txt"):
                    # 拼接完整文件路径并添加到列表
                    file_list.append(os.path.join(filepath, filename))
        return file_list

    def get_content(self, max_token_len: int = 600, cover_content: int = 150):
        """
        读取所有文件内容，并按指定token长度进行分块处理
        :param max_token_len: 每个块的最大token长度，默认600
        :param cover_content: 块之间重叠的内容长度（字符数），用于保持上下文连贯性，默认150
        :return: 所有文件分块后的内容列表
        """
        docs = []
        # 遍历每个文件并处理
        for file in self.file_list:
            # 读取文件内容
            content = self.read_file_content(file)
            # 对内容进行分块
            chunk_content = self.get_chunk(
                content, max_token_len=max_token_len, cover_content=cover_content)
            # 将分块结果添加到总列表
            docs.extend(chunk_content)
        return docs

    @classmethod
    def get_chunk(cls, text: str, max_token_len: int = 600, cover_content: int = 150):
        """
        将文本按token长度分块，处理长文本并保持块之间的重叠
        :param text: 要分块的原始文本
        :param max_token_len: 每个块的最大token长度
        :param cover_content: 块之间重叠的内容长度（字符数）
        :return: 分块后的文本列表
        """
        chunk_text = []  # 存储分块结果

        curr_len = 0  # 当前块的token长度
        curr_chunk = ''  # 当前块的文本内容

        # 实际可用的token长度 = 最大长度 - 重叠部分（为重叠内容预留空间）
        token_len = max_token_len - cover_content
        # 按行分割文本（假设行是有意义的文本单元）
        lines = text.splitlines()

        for line in lines:
            # 去除行首尾空格，但保留行内空格
            line = line.strip()
            # 计算当前行的token长度
            line_len = len(enc.encode(line))
            
            # 情况1：当前行的token长度超过最大限制
            if line_len > max_token_len:
                # 如果当前块有内容，先保存
                if curr_chunk:
                    chunk_text.append(curr_chunk)
                    curr_chunk = ''
                    curr_len = 0
                
                # 将超长行按token长度分割成多个块
                line_tokens = enc.encode(line)
                # 计算需要分成多少块
                num_chunks = (len(line_tokens) + token_len - 1) // token_len
                
                for i in range(num_chunks):
                    # 计算当前块的token起始和结束位置
                    start_token = i * token_len
                    end_token = min(start_token + token_len, len(line_tokens))
                    
                    # 将token片段解码回文本
                    chunk_tokens = line_tokens[start_token:end_token]
                    chunk_part = enc.decode(chunk_tokens)
                    
                    # 除了第一个块，其他块都添加前一个块的结尾作为重叠内容
                    if i > 0 and chunk_text:
                        prev_chunk = chunk_text[-1]
                        # 取前一个块的最后cover_content个字符作为重叠内容
                        cover_part = prev_chunk[-cover_content:] if len(prev_chunk) > cover_content else prev_chunk
                        chunk_part = cover_part + chunk_part
                    
                    chunk_text.append(chunk_part)
                
                # 重置当前块状态
                curr_chunk = ''
                curr_len = 0
                
            # 情况2：当前行可以加入当前块（加上换行符的1个token）
            elif curr_len + line_len + 1 <= token_len:  # +1 是为换行符预留的token
                if curr_chunk:  # 如果当前块已有内容，先加换行符
                    curr_chunk += '\n'
                    curr_len += 1  # 换行符算1个token
                curr_chunk += line  # 添加当前行文本
                curr_len += line_len  # 更新当前块的token长度
            # 情况3：当前行无法加入当前块，需要开始新块
            else:
                # 保存当前块
                if curr_chunk:
                    chunk_text.append(curr_chunk)
                
                # 开始新块，添加与前一块的重叠内容
                if chunk_text:  # 如果已有块，添加重叠部分
                    prev_chunk = chunk_text[-1]
                    cover_part = prev_chunk[-cover_content:] if len(prev_chunk) > cover_content else prev_chunk
                    curr_chunk = cover_part + '\n' + line
                    # 计算新块的初始token长度（重叠部分+换行符+当前行）
                    curr_len = len(enc.encode(cover_part)) + 1 + line_len
                else:  # 如果是第一个块，直接添加当前行
                    curr_chunk = line
                    curr_len = line_len

        # 添加最后一个未处理的块（如果有内容）
        if curr_chunk:
            chunk_text.append(curr_chunk)

        return chunk_text

    @classmethod
    def read_file_content(cls, file_path: str):
        """
        根据文件类型读取内容（目前仅支持txt文件）
        :param file_path: 文件路径
        :return: 文件内容字符串
        :raises ValueError: 如果文件类型不支持
        """
        if file_path.endswith('.txt'):
            return cls.read_text(file_path)
        else:
            raise ValueError("Unsupported file type")  # 抛出不支持文件类型的异常

    @classmethod
    def read_text(cls, file_path: str):
        """
        读取文本文件内容
        :param file_path: txt文件路径
        :return: 文件内容字符串
        """
        # 使用utf-8编码打开并读取文件
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()


class Documents:
    """
    读取已分类的JSON格式文档的类
    用于获取预先处理好的JSON格式内容
    """
    def __init__(self, path: str = '') -> None:
        """
        初始化Documents实例
        :param path: JSON文件路径，默认为空字符串
        """
        self.path = path  # 存储JSON文件路径
    
    def get_content(self):
        """
        读取并解析JSON文件内容
        :return: 解析后的JSON数据（通常为字典或列表）
        """
        with open(self.path, mode='r', encoding='utf-8') as f:
            content = json.load(f)  # 加载并解析JSON数据
        return content
