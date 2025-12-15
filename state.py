from typing import TypedDict, List

class RagState(TypedDict):
    question: str       # 用户的问题
    context: List[str]  # 检索到的文档片段
    answer: str         # 最终生成的回答