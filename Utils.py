import os
import json
from typing import List

try:
    import tiktoken
    enc = tiktoken.get_encoding('cl100k_base')
except Exception:
    enc = None


def _token_len(text: str) -> int:
    if enc is not None:
        return len(enc.encode(text))
    return max(1, len(text) // 2)


class ReadFiles:
    def __init__(self, path: str) -> None:
        self._path = path
        self.file_list = self.get_files()

    def get_files(self) -> List[str]:
        file_list = []
        for filepath, _, filenames in os.walk(self._path):
            for filename in filenames:
                if filename.endswith('.txt'):
                    file_list.append(os.path.join(filepath, filename))
        return sorted(file_list)

    def get_content(self, max_token_len: int = 600, cover_content: int = 150) -> List[str]:
        docs = []
        for file in self.file_list:
            content = self.read_file_content(file)
            docs.extend(self.get_chunk(content, max_token_len, cover_content))
        return [d.strip() for d in docs if d and d.strip()]

    @classmethod
    def get_chunk(cls, text: str, max_token_len: int = 600, cover_content: int = 150) -> List[str]:
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        chunks, curr, curr_len = [], '', 0
        for line in lines:
            line_len = _token_len(line)
            if curr and curr_len + line_len > max_token_len:
                chunks.append(curr)
                cover = curr[-cover_content:] if cover_content > 0 else ''
                curr = (cover + '\n' + line).strip() if cover else line
                curr_len = _token_len(curr)
            else:
                curr = (curr + '\n' + line).strip() if curr else line
                curr_len += line_len
        if curr:
            chunks.append(curr)
        return chunks

    @classmethod
    def read_file_content(cls, file_path: str) -> str:
        if file_path.endswith('.txt'):
            return cls.read_text(file_path)
        raise ValueError(f'Unsupported file type: {file_path}')

    @classmethod
    def read_text(cls, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()


class Documents:
    def __init__(self, path: str = '') -> None:
        self.path = path

    def get_content(self):
        with open(self.path, 'r', encoding='utf-8') as f:
            return json.load(f)
