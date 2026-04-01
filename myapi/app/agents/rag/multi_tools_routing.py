"""
多 Tools 注册与自动路由示例

演示：
1. 注册多个 ToolNode
2. 根据 tool_calls 自动路由到不同节点
3. 合并多个 Tool 的结果
4. 循环调用直到 LLM 不再调用工具
"""

from typing import TypedDict, Literal
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool, ToolCall
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode


# ======================
# 1. 定义多个工具
# ======================

@tool
def retrieve_blog(query: str) -> str:
    """从博客中检索信息"""
    return f"[博客检索] 关于 '{query}' 的相关文章..."


@tool
def search_web(query: str) -> str:
    """从网络搜索信息"""
    return f"[网络搜索] '{query}' 的搜索结果..."


@tool
def calculator(expression: str) -> str:
    """数学计算器"""
    try:
        result = eval(expression)
        return f"[计算] {expression} = {result}"
    except Exception as e:
        return f"[计算错误] {e}"


# 工具列表
TOOLS = [retrieve_blog, search_web, calculator]


# ======================
# 2. 自定义 State（带迭代计数，防止无限循环）
# ======================

class AgentState(TypedDict):
    messages: list
    step: int  # 当前迭代次数


# ======================
# 3. 路由函数
# ======================

def route_by_tool_call(state: AgentState) -> Literal["retrieve_blog", "search_web", "calculator", "generate"]:
    """
    根据 tool_calls 决定下一步路由

    流程:
    - 有 tool_calls → 执行对应工具
    - 无 tool_calls 且 step > 0 → 生成最终回答
    - 无 tool_calls 且 step == 0 → 直接回复
    """
    messages = state["messages"]
    last_message = messages[-1]

    # 如果没有 tool_calls，根据 step 决定
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        if state["step"] > 0:
            return "generate"  # 有过工具调用，生成最终回答
        else:
            return END  # 从未调用工具，直接结束

    # 获取第一个 tool_call 的名称
    first_tool = last_message.tool_calls[0]["name"]

    # 路由到对应工具
    tool_map = {
        "retrieve_blog": "retrieve_blog",
        "search_web": "search_web",
        "calculator": "calculator",
    }
    return tool_map.get(first_tool, END)


# ======================
# 4. 节点函数
# ======================

def llm_node(state: AgentState) -> AgentState:
    """LLM 决定是否调用工具"""
    from app.agents.model.model_clients import default_model

    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    # 构造提示
    prompt = f"用户问题: {last_message}\n\n决定是否调用工具(blog搜索/网络搜索/计算器)来回答。"

    # 调用 LLM（传入工具）
    response = default_model.bind_tools(TOOLS).invoke(prompt)

    return {
        "messages": [response],
        "step": state.get("step", 0)
    }


def generate_node(state: AgentState) -> AgentState:
    """基于工具结果生成最终回答"""
    from app.agents.model.model_clients import default_model

    messages = state["messages"]

    # 收集所有工具结果
    tool_results = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_results.append(msg.content)

    # 构造最终提示
    last_human_msg = messages[0].content if messages else ""
    final_prompt = f"""根据以下工具结果回答用户问题。

用户问题: {last_human_msg}

工具结果:
{"---".join(tool_results)}

请基于以上信息生成最终回答。"""

    response = default_model.invoke(final_prompt)

    return {"messages": [*messages, response], "step": state.get("step", 0)}


# ======================
# 5. 构建 Graph
# ======================

workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("llm", llm_node)
workflow.add_node("retrieve_blog", ToolNode([retrieve_blog]))
workflow.add_node("search_web", ToolNode([search_web]))
workflow.add_node("calculator", ToolNode([calculator]))
workflow.add_node("generate", generate_node)

# 添加边
workflow.add_edge(START, "llm")

# LLM 条件路由
workflow.add_conditional_edges(
    "llm",
    route_by_tool_call,
    {
        "retrieve_blog": "retrieve_blog",
        "search_web": "search_web",
        "calculator": "calculator",
        "generate": "generate",
        END: END,
    }
)

# 工具执行完后回到 LLM（step + 1）
workflow.add_edge("retrieve_blog", "llm")
workflow.add_edge("search_web", "llm")
workflow.add_edge("calculator", "llm")

# 生成回答后结束
workflow.add_edge("generate", END)

# 编译
graph = workflow.compile()


# ======================
# 6. 执行示例
# ======================

if __name__ == "__main__":
    print("=== 多 Tools 路由示例 ===\n")

    # 流程图：
    # START → llm → [retrieve_blog|search_web|calculator] → llm → ... → generate → END
    #
    # 循环直到 LLM 不再调用工具

    print("流程:")
    print("  START")
    print("    ↓")
    print("  llm (决定调用哪个工具)")
    print("    ↓")
    print("  [retrieve_blog | search_web | calculator] (执行工具)")
    print("    ↓")
    print("  llm (基于结果决定是否继续)")
    print("    ↓")
    print("  ... (循环直到无工具调用)")
    print("    ↓")
    print("  generate (生成最终回答)")
    print("    ↓")
    print("  END")

    print("\n" + "=" * 50)

    # 执行
    initial_state = {
        "messages": [HumanMessage(content="你好，AI Agent是什么？请帮我搜索并计算1+1")],
        "step": 0
    }

    print("\n执行结果:")
    for event in graph.stream(initial_state, stream_mode="values"):
        print(event)
