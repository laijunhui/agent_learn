"""
Plan-Execute 和 ReAct Agent 实现

基于 LangGraph，支持多工具调用
"""

from typing import TypedDict, Literal, Annotated
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool, Tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.constants import Send
import operator
from app.agents.model.model_clients import get_model

llm = get_model(extra_body={"reasoning": {"effort": "none"}, "reasoning_split": True, "chat_template_kwargs": {"enable_thinking": False}})


# ======================
# 1. 定义工具
# ======================

@tool
def retrieve_blog(query: str) -> str:
    """从博客中检索 AI Agent 相关技术文章"""
    return f"[博客检索] 关于 '{query}' 的内容...\n1. Tree of Thought\n2. Chain of Thought\n3. ReAct"


@tool
def search_web(query: str) -> str:
    """从网络搜索最新信息"""
    return f"[网络搜索] '{query}' 最新结果:\n- '{query}' 的使用结果A \n"


@tool
def calculator(expression: str) -> str:
    """数学计算器"""
    try:
        result = eval(expression)
        return f"[计算] {expression} = {result}"
    except Exception as e:
        return f"[错误] {e}"


TOOLS = [retrieve_blog, search_web, calculator]


# ======================
# 2. ReAct Agent
# ======================

class ReactAgentState(TypedDict):
    """ReAct Agent 状态"""
    messages: Annotated[list, operator.add]  # 消息列表，追加模式
    observation: str  # 当前观察结果


def react_llm_node(state: ReactAgentState):
    """ReAct 的 LLM 节点 - 生成思考和行动"""

    # 绑定工具
    llm = llm.bind_tools(TOOLS)

    # 调用 LLM，传入完整消息历史
    response = llm.invoke(state["messages"])

    return {"messages": [response]}


def react_tool_node(state: ReactAgentState):
    """ReAct 的工具执行节点"""
    last_message = state["messages"][-1]

    # 执行工具
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_call = last_message.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        # 找到对应工具
        for t in TOOLS:
            if t.name == tool_name:
                result = t.invoke(tool_args)
                return {
                    "messages": [ToolMessage(content=str(result), name=tool_name, tool_call_id=tool_call["id"])],
                    "observation": str(result)
                }

    return {"messages": [], "observation": ""}


def should_continue_react(state: ReactAgentState) -> Literal["tools", "generate"]:
    """ReAct 决定是否继续（还有工具调用）还是结束"""
    messages = state["messages"]
    if not messages:
        return "generate"

    last_message = messages[-1]

    # 如果 LLM 调用了工具，继续执行
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # 否则生成最终回答
    return "generate"


def react_generate_node(state: ReactAgentState):
    """ReAct 的生成节点"""

    # 收集所有内容
    all_content = []
    for msg in state["messages"]:
        if hasattr(msg, "content") and msg.content:
            all_content.append(msg.content)

    context = "\n\n".join(all_content)
    prompt = f"基于以下过程回答用户：\n\n{context}\n\n请生成最终回答："

    response = llm.invoke(prompt)
    return {"messages": [response]}


def build_react_agent() -> StateGraph:
    """构建 ReAct Agent"""

    workflow = StateGraph(ReactAgentState)

    # 添加节点
    workflow.add_node("llm", react_llm_node)
    workflow.add_node("tools", react_tool_node)
    workflow.add_node("generate", react_generate_node)

    # 添加边
    workflow.add_edge(START, "llm")

    workflow.add_conditional_edges(
        "llm",
        should_continue_react,
        {
            "tools": "tools",
            "generate": "generate"
        }
    )

    # 工具执行完后回 LLM
    workflow.add_edge("tools", "llm")
    workflow.add_edge("generate", END)

    return workflow.compile()


# ======================
# 3. Plan-Execute Agent
# ======================

class PlanExecuteState(TypedDict):
    """Plan-Execute 状态"""
    messages: Annotated[list, operator.add]
    plan: list[str]  # 待执行的任务列表
    pending_tasks: list[str]  # 尚未执行的任务
    completed_results: list[str]  # 已完成任务的结果
    current_task: str  # 当前执行的任务
    needs_replan_eval: bool  # 是否需要评估是否重规划（区分"执行完毕"和"已评估完毕"）


def plan_node(state: PlanExecuteState):
    """Plan 节点 - 分析问题并制定执行计划"""
    

    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    # 让 LLM 生成计划
    prompt = f"""用户问题: {last_message}

请将这个问题分解成可执行的任务步骤。
只输出任务列表，每行一个任务，用数字编号。
不要超过5个步骤。

格式：
1. 任务1
2. 任务2
..."""

    response = llm.invoke(prompt)
    plan_text = response.content.split("</think>")[-1].strip()  # 提取任务列表部分

    # 解析计划（简单按行分割）
    lines = [l.strip() for l in plan_text.split("\n") if l.strip()]
    tasks = [l for l in lines if l and (l[0].isdigit() or l.startswith("-"))]

    return {
        "plan": tasks,
        "pending_tasks": tasks,
        "completed_results": [],
        "needs_replan_eval": False,
    }


def execute_node(state: PlanExecuteState):
    """Execute 节点 - 执行单个任务"""

    pending = state["pending_tasks"]
    if not pending:
        return {"current_task": "", "pending_tasks": []}

    current_task = pending[0]
    remaining_tasks = pending[1:]

    # 调用 LLM 执行任务（带工具）
    prompt = f"执行任务: {current_task}\n\n请判断是否需要调用工具，需要的话调用工具。"

    llm_local = llm.bind_tools(TOOLS)
    response = llm_local.invoke(prompt)

    # 如果有工具调用，执行工具
    result_content = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tool_call in response.tool_calls:
            for t in TOOLS:
                if t.name == tool_call["name"]:
                    tool_result = t.invoke(tool_call["args"])
                    result_content += f"\n\n[{t.name} 结果]: {tool_result}"

    return {
        "current_task": current_task,
        "pending_tasks": remaining_tasks,
        "completed_results": state["completed_results"] + [f"{current_task}: {result_content}"],
        "needs_replan_eval": len(remaining_tasks) == 0,  # 所有任务执行完毕，需要评估
    }


def should_execute_continue(state: PlanExecuteState) -> Literal["execute", "replan", "generate"]:
    """决定下一步：继续执行还是结束"""
    # 有待执行任务，继续执行
    if state["pending_tasks"]:
        return "execute"
    # 所有任务执行完毕
    # needs_replan_eval=True → 需要评估是否重规划，去 replan_node
    # needs_replan_eval=False → 已评估完毕，结果充分，直接生成
    if state.get("needs_replan_eval", False):
        return "replan"
    return "generate"


def replan_node(state: PlanExecuteState):
    """Replan 节点 - 评估结果是否充分，决定是否重规划"""

    original_question = state["messages"][0].content if state["messages"] else ""
    completed = state["completed_results"]
    plan = state["plan"]

    # 单次 LLM 调用：评估结果 + 生成新计划（如果需要）
    prompt = f"""原始问题: {original_question}

执行计划:
{chr(10).join(plan)}

执行结果:
{chr(10).join(completed)}

评估执行结果是否充分回答了原始问题：
- 如果充分，只输出 "PLAN: sufficient"（不带任何任务）
- 如果不充分，需要补充或调整，输出 "PLAN: " 后面跟新的任务列表（最多3个），格式如：
  PLAN: 1. 新任务1
        2. 新任务2"""

    response = llm.invoke(prompt)
    content = response.content.strip()

    # 解析 LLM 返回内容
    if content.startswith("PLAN: sufficient") or "sufficient" in content.split("\n")[0].lower():
        # 结果充分，不需要新任务 → pending_tasks 为空 → 进入 generate
        return {
            "pending_tasks": [],
            "completed_results": state["completed_results"],
            "plan": state["plan"],
            "needs_replan_eval": False,  # 评估完毕，重置标志
        }

    # 提取新任务
    lines = content.split("\n")
    new_tasks = []
    for line in lines[1:]:  # 跳过第一行 "PLAN: ..."
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith("-")):
            new_tasks.append(line)

    # 去重，排除已完成的任务
    existing_results = set(state["completed_results"])
    filtered_tasks = [t for t in new_tasks if t not in existing_results]

    # 更新 plan：追加新任务
    updated_plan = state["plan"] + filtered_tasks[:3] if filtered_tasks else state["plan"]

    return {
        "pending_tasks": filtered_tasks[:3] if filtered_tasks else [],
        "completed_results": state["completed_results"],
        "plan": updated_plan,
        "needs_replan_eval": False,  # 评估完毕，重置标志
    }


def generate_node(state: PlanExecuteState):
    """Generate 节点 - 基于执行结果生成最终回答"""

    results = state["completed_results"]
    original_question = state["messages"][0].content if state["messages"] else ""

    prompt = f"""问题: {original_question}

执行结果:
{chr(10).join(results)}

请基于执行结果生成最终回答。"""

    response = llm.invoke(prompt)
    return {"messages": [response]}


def build_plan_execute_agent() -> StateGraph:
    """构建 Plan-Execute Agent"""

    workflow = StateGraph(PlanExecuteState)

    # 添加节点
    workflow.add_node("plan", plan_node)
    workflow.add_node("execute", execute_node)
    workflow.add_node("replan", replan_node)
    workflow.add_node("generate", generate_node)

    # 添加边
    workflow.add_edge(START, "plan")

    # plan 后执行
    workflow.add_edge("plan", "execute")

    # execute 条件循环
    workflow.add_conditional_edges(
        "execute",
        should_execute_continue,
        {
            "execute": "execute",  # 继续执行下一个任务
            "replan": "replan",   # 需要重规划
            "generate": "generate" # 生成最终回答
        }
    )

    # replan 后继续执行
    workflow.add_edge("replan", "execute")

    workflow.add_edge("generate", END)

    return workflow.compile()


# ======================
# 4. 流式输出测试用例
# ======================

async def test_react_agent_stream():
    """ReAct Agent 流式输出测试"""
    print("\n" + "=" * 60)
    print("ReAct Agent 流式输出测试")
    print("=" * 60)

    from langgraph.graph import MessagesState

    react_graph = build_react_agent()

    print("\n--- 输入问题: 什么是 Tree of Thought? ---\n")

    # 使用 astream 异步流式输出
    async for event in react_graph.astream(
        {"messages": [HumanMessage(content="什么是 Tree of Thought?")], "observation": ""},
        stream_mode="values"
    ):
        messages = event.get("messages", [])
        if messages:
            last_msg = messages[-1]
            if hasattr(last_msg, "type"):
                print(f"[{last_msg.type.upper()}] ", end="")
            if hasattr(last_msg, "content") and last_msg.content:
                content = last_msg.content
                # 如果内容过长，截断显示
                if len(content) > 200:
                    print(f"{content[:200]}...")
                else:
                    print(content)
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    print(f"  → 工具调用: {tc['name']}({tc['args']})")
            if hasattr(last_msg, "name") and last_msg.name:
                print(f"  → 工具结果: {last_msg.content[:100]}...")
        print()


async def test_plan_execute_agent_stream():
    """Plan-Execute Agent 流式输出测试"""
    print("\n" + "=" * 60)
    print("Plan-Execute Agent 流式输出测试")
    print("=" * 60)

    plan_execute_graph = build_plan_execute_agent()

    print("\n--- 输入问题: 帮我搜索 AI Agent 的文章并计算 10+20 ---\n")

    # 使用 astream 异步流式输出
    async for event in plan_execute_graph.astream(
        {
            "messages": [HumanMessage(content="帮我搜索 AI Agent 的文章并计算 10+20")],
            "plan": [],
            "pending_tasks": [],
            "completed_results": [],
            "current_task": "",
            "needs_replan_eval": False,
        },
        stream_mode="values"
    ):
        # 输出 plan
        if "plan" in event and event["plan"]:
            print(f"[PLAN] 制定了 {len(event['plan'])} 个任务:")
            for i, task in enumerate(event["plan"], 1):
                print(f"  {i}. {task}")

        # 输出 pending_tasks
        if "pending_tasks" in event and event["pending_tasks"]:
            print(f"[PENDING] 待执行: {event['pending_tasks']}")

        # 输出 current_task
        if "current_task" in event and event["current_task"]:
            print(f"\n[EXECUTE] 执行任务: {event['current_task']}")

        # 输出 completed_results
        if "completed_results" in event and event["completed_results"]:
            print(f"\n[RESULTS] 已完成 {len(event['completed_results'])} 个结果:")
            for result in event["completed_results"]:
                if len(result) > 100:
                    print(f"  - {result[:100]}...")
                else:
                    print(f"  - {result}")

        # 输出 needs_replan_eval
        if "needs_replan_eval" in event:
            print(f"\n[EVAL] needs_replan_eval: {event['needs_replan_eval']}")

        # 输出 messages
        if "messages" in event:
            messages = event["messages"]
            if messages:
                last_msg = messages[-1]
                if hasattr(last_msg, "content") and last_msg.content:
                    content = last_msg.content
                    if len(content) > 150:
                        print(f"\n[MESSAGE] {content[:150]}...")
                    else:
                        print(f"\n[MESSAGE] {content}")
        print()


def test_react_agent_sync():
    """ReAct Agent 同步流式输出测试"""
    print("\n" + "=" * 60)
    print("ReAct Agent 同步流式输出测试")
    print("=" * 60)

    react_graph = build_react_agent()

    print("\n--- 输入问题: 5+3 等于多少? ---\n")

    # 使用 stream 同步流式输出 (stream_mode="values" 返回状态值)
    for event in react_graph.stream(
        {"messages": [HumanMessage(content="5+3等于多少?")], "observation": ""},
        stream_mode="values"
    ):
        # stream_mode="values" 直接返回状态字典
        print(f"\n{'='*40}")
        print(f">>> 状态更新")
        print(f"{'='*40}")

        if "messages" in event:
            for msg in event["messages"]:
                if hasattr(msg, "content") and msg.content:
                    content = msg.content
                    if len(content) > 100:
                        content = content[:100] + "..."
                    print(f"    [{msg.type}] {content}")
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"    [TOOL_CALL] {tc['name']}({tc['args']})")
                if hasattr(msg, "name") and msg.name:  # ToolMessage
                    print(f"    [TOOL_RESULT] {msg.content[:80]}...")

        if "observation" in event and event["observation"]:
            print(f"    [OBSERVATION] {event['observation'][:80]}...")


def test_plan_execute_sync():
    """Plan-Execute Agent 同步流式输出测试"""
    print("\n" + "=" * 60)
    print("Plan-Execute Agent 同步流式输出测试")
    print("=" * 60)

    plan_execute_graph = build_plan_execute_agent()

    print("\n--- 输入问题: 搜索博客 AI Agent, 并计算 100-50 ---\n")

    # 使用 stream 同步流式输出 (stream_mode="values" 返回状态快照)
    for event in plan_execute_graph.stream(
        {
            "messages": [HumanMessage(content="搜索博客 AI Agent, 并计算 100-50")],
            "plan": [],
            "pending_tasks": [],
            "completed_results": [],
            "current_task": "",
            "needs_replan_eval": False,
        },
        stream_mode="values"
    ):
        print(f"\n{'='*40}")
        print(f">>> 状态更新")
        print(f"{'='*40}")

        if "plan" in event and event["plan"]:
            print(f"    plan: {event['plan']}")
        if "pending_tasks" in event and event["pending_tasks"]:
            print(f"    pending_tasks: {event['pending_tasks']}")
        if "completed_results" in event and event["completed_results"]:
            print(f"    completed_results: {event['completed_results']}")
        if "current_task" in event and event["current_task"]:
            print(f"    current_task: {event['current_task']}")
        if "needs_replan_eval" in event:
            print(f"    needs_replan_eval: {event['needs_replan_eval']}")
        if "messages" in event:
            messages = event["messages"]
            if messages:
                last_msg = messages[-1]
                if hasattr(last_msg, "content") and last_msg.content:
                    content = last_msg.content
                    if len(content) > 150:
                        content = content[:150] + "..."
                    print(f"    messages[-1]: {content}")


if __name__ == "__main__":
    import asyncio

    print("=" * 60)
    print("LangGraph 流式输出测试")
    print("=" * 60)

    # 运行同步版本测试
    # test_react_agent_sync()
    print("\n")
    test_plan_execute_sync()

    # # 运行异步版本测试
    # asyncio.run(test_react_agent_stream())
    # asyncio.run(test_plan_execute_agent_stream())

    # print("\n" + "=" * 60)
    # print("测试完成!")
    # print("=" * 60)
