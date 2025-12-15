from langgraph.graph import StateGraph, START, END
from state import RagState
# 注意：引用的是 nodes_opt
from nodes_opt import retrieve_node, generate_node

workflow = StateGraph(RagState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()