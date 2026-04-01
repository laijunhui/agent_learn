"""
多 Agent 协作模式实现

包含常见的多 Agent 协作模式：
1. Supervisor Pattern - 一个 Supervisor 协调多个 Worker
2. Hierarchical Pattern - 多层级 Manager → Worker
3. Parallel Execution Pattern - 并行执行多个 Agent
4. Sequential Pipeline Pattern - 流水线式处理
5. Supervisor with Handoff - 支持 Agent 间转交的协调模式
"""

from typing import TypedDict, Literal, Annotated, Sequence
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool, Tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
import operator


# ======================
# 工具定义
# ======================

@tool
def search_news(topic: str) -> str:
    """搜索新闻 topic 相关的最新资讯"""
    return f"[新闻] 关于 '{topic}' 的最新资讯:\n- 行业动态 A\n- 行业动态 B\n- 行业动态 C"


@tool
def search_web(query: str) -> str:
    """从网络搜索信息"""
    return f"[搜索] '{query}' 的搜索结果:\n- 相关结果1\n- 相关结果2"


@tool
def calculator(expression: str) -> str:
    """数学计算器"""
    try:
        result = eval(expression)
        return f"[计算] {expression} = {result}"
    except Exception as e:
        return f"[错误] {e}"


@tool
def code_executor(code: str) -> str:
    """执行 Python 代码并返回结果"""
    try:
        result = eval(code)
        return f"[代码执行] {code} = {result}"
    except Exception as e:
        return f"[错误] {e}"


TOOLS = [search_news, search_web, calculator, code_executor]


# ======================
# Pattern 1: Supervisor Pattern
# 一个 Supervisor 协调多个专业 Worker
# ======================

class SupervisorState(TypedDict):
    messages: Annotated[list, operator.add]
    next_action: str  # 下一步行动: worker 名称或 "finish"
    worker_result: str  # worker 执行结果


def supervisor_node(state: SupervisorState) -> SupervisorState:
    """Supervisor 决定下一步交给哪个 Worker 处理"""
    from app.agents.model.model_clients import default_model

    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    # Supervisor 的任务是指派工作，不直接执行工具
    prompt = f"""你是一个 Supervisor，负责协调多个专业 Worker 完成复杂任务。

当前用户请求: {last_message}

可用的 Worker:
- researcher: 负责搜索和检索信息
- calculator: 负责数学计算
- coder: 负责执行代码

判断下一步应该交给哪个 Worker 处理，或者任务已完成：
- 如果需要搜索信息 → 返回 "researcher"
- 如果需要进行计算 → 返回 "calculator"
- 如果需要执行代码 → 返回 "coder"
- 如果任务已经完成 → 返回 "finish"

只输出 worker 名称或 "finish"，不要输出其他内容。"""

    response = default_model.invoke(prompt)
    action = response.content.strip().lower()

    # 验证 action 是否有效
    valid_actions = ["researcher", "calculator", "coder", "finish"]
    if action not in valid_actions:
        action = "finish"

    return {"next_action": action, "worker_result": ""}


def researcher_node(state: SupervisorState) -> SupervisorState:
    """Researcher Worker - 负责搜索信息"""
    from app.agents.model.model_clients import default_model

    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    llm = default_model.bind_tools(TOOLS)
    response = llm.invoke([
        HumanMessage(content=f"搜索与以下问题相关的信息: {last_message}")
    ])

    # 执行工具调用
    result_content = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in TOOLS:
                if t.name == tc["name"]:
                    tool_result = t.invoke(tc["args"])
                    result_content += f"\n\n[{t.name} 结果]: {tool_result}"

    return {"worker_result": result_content}


def calculator_node(state: SupervisorState) -> SupervisorState:
    """Calculator Worker - 负责计算"""
    from app.agents.model.model_clients import default_model

    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    llm = default_model.bind_tools(TOOLS)
    response = llm.invoke([
        HumanMessage(content=f"分析以下问题中需要计算的部分并执行: {last_message}")
    ])

    result_content = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in TOOLS:
                if t.name == tc["name"]:
                    tool_result = t.invoke(tc["args"])
                    result_content += f"\n\n[{t.name} 结果]: {tool_result}"

    return {"worker_result": result_content}


def coder_node(state: SupervisorState) -> SupervisorState:
    """Coder Worker - 负责执行代码"""
    from app.agents.model.model_clients import default_model

    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    llm = default_model.bind_tools(TOOLS)
    response = llm.invoke([
        HumanMessage(content=f"分析以下问题，编写并执行代码: {last_message}")
    ])

    result_content = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in TOOLS:
                if t.name == tc["name"]:
                    tool_result = t.invoke(tc["args"])
                    result_content += f"\n\n[{t.name} 结果]: {tool_result}"

    return {"worker_result": result_content}


def should_continue_supervisor(state: SupervisorState) -> Literal["researcher", "calculator", "coder", "finish"]:
    """根据 supervisor 的决策决定下一步"""
    return state["next_action"]


def build_supervisor_agent() -> StateGraph:
    """构建 Supervisor Agent"""
    workflow = StateGraph(SupervisorState)

    # 添加节点
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("calculator", calculator_node)
    workflow.add_node("coder", coder_node)

    # 添加边
    workflow.add_edge(START, "supervisor")

    # Supervisor 决策分支
    workflow.add_conditional_edges(
        "supervisor",
        should_continue_supervisor,
        {
            "researcher": "researcher",
            "calculator": "calculator",
            "coder": "coder",
            "finish": END,
        }
    )

    # Worker 执行完后回到 Supervisor
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("calculator", "supervisor")
    workflow.add_edge("coder", "supervisor")

    return workflow.compile()


# ======================
# Pattern 2: Hierarchical Pattern
# Manager → Worker 多层级结构
# ======================

class ManagerState(TypedDict):
    messages: Annotated[list, operator.add]
    task_type: str  # research, analysis, coding, finish
    sub_tasks: list[str]  # 子任务列表
    results: list[str]  # 子任务结果


class WorkerState(TypedDict):
    messages: Annotated[list, operator.add]
    task: str  # 当前任务
    result: str  # 任务结果


def manager_node(state: ManagerState) -> ManagerState:
    """Manager 分解任务并分配给 Worker"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""你是一个 Manager，需要将复杂任务分解为子任务。

用户请求: {last_message}

将任务分解为简单的子任务，每个子任务只涉及一个操作类型：
- research: 搜索和检索信息
- analysis: 分析和推理
- coding: 编写和执行代码

输出格式：
TASK_TYPE: <research|analysis|coding>
SUB_TASKS:
1. 子任务1
2. 子任务2
...
（最多3个子任务）"""

    response = default_model.invoke(prompt)
    content = response.content.strip()

    # 解析响应
    lines = content.split("\n")
    task_type = "finish"
    sub_tasks = []

    for line in lines:
        if line.startswith("TASK_TYPE:"):
            task_type = line.split(":", 1)[1].strip()
        elif line.strip() and (line.strip()[0].isdigit() or line.startswith("-")):
            sub_tasks.append(line.strip())

    if task_type == "finish" or not sub_tasks:
        task_type = "finish"
        sub_tasks = []

    return {
        "task_type": task_type,
        "sub_tasks": sub_tasks,
        "results": []
    }


def worker_node(state: WorkerState) -> WorkerState:
    """Worker 执行具体任务"""
    from app.agents.model.model_clients import default_model

    llm = default_model.bind_tools(TOOLS)
    response = llm.invoke([
        HumanMessage(content=f"执行任务: {state['task']}")
    ])

    result_content = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in TOOLS:
                if t.name == tc["name"]:
                    tool_result = t.invoke(tc["args"])
                    result_content += f"\n\n[{t.name} 结果]: {tool_result}"

    return {"result": result_content}


def manager_should_continue(state: ManagerState) -> Literal["worker", "finish"]:
    """Manager 决定是否继续分配任务"""
    if state["sub_tasks"]:
        return "worker"
    return "finish"


def build_hierarchical_agent() -> StateGraph:
    """构建 Hierarchical Agent"""
    workflow = StateGraph(ManagerState)

    workflow.add_node("manager", manager_node)
    workflow.add_node("worker", worker_node)

    workflow.add_edge(START, "manager")

    workflow.add_conditional_edges(
        "manager",
        manager_should_continue,
        {"worker": "worker", "finish": END}
    )

    # Worker 执行完后回到 Manager
    workflow.add_edge("worker", "manager")

    return workflow.compile()


# ======================
# Pattern 3: Parallel Execution Pattern
# 并行执行多个 Agent，最后汇总结果
# ======================

class ParallelState(TypedDict):
    messages: Annotated[list, operator.add]
    research_result: str  # 研究结果
    calculation_result: str  # 计算结果
    code_result: str  # 代码结果
    final_response: str  # 最终回答


def research_task(state: ParallelState) -> ParallelState:
    """并行任务1: 研究"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    llm = default_model.bind_tools([search_news, search_web])
    response = llm.invoke([
        HumanMessage(content=f"搜索与 '{last_message}' 相关的信息")
    ])

    result = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "search_news":
                result += "\n" + search_news.invoke(tc["args"])
            elif tc["name"] == "search_web":
                result += "\n" + search_web.invoke(tc["args"])

    return {"research_result": result}


def calculation_task(state: ParallelState) -> ParallelState:
    """并行任务2: 计算"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    # 提取可能需要计算的部分
    prompt = f"从以下问题中提取需要计算的部分（如果有），只返回表达式或 'NO_CALC': {last_message}"
    calc_prompt = default_model.invoke(prompt).content.strip()

    if "NO_CALC" not in calc_prompt.upper() and calc_prompt:
        try:
            result = calculator.invoke({"expression": calc_prompt})
        except:
            result = "[计算] 无需计算或计算失败"
    else:
        result = "[计算] 此问题无需计算"

    return {"calculation_result": result}


def code_task(state: ParallelState) -> ParallelState:
    """并行任务3: 代码执行"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    llm = default_model.bind_tools([code_executor])
    response = llm.invoke([
        HumanMessage(content=f"分析以下问题，如果需要执行代码才能回答，请生成并执行: {last_message}")
    ])

    result = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "code_executor":
                result += "\n" + code_executor.invoke(tc["args"])

    return {"code_result": result}


def aggregate_node(state: ParallelState) -> ParallelState:
    """汇总所有并行任务结果"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    research = state.get("research_result", "")
    calculation = state.get("calculation_result", "")
    code = state.get("code_result", "")

    prompt = f"""用户问题: {last_message}

各模块执行结果:
[研究] {research}
[计算] {calculation}
[代码] {code}

请综合以上结果，给出完整的回答。"""

    response = default_model.invoke(prompt)
    return {"final_response": response.content}


def build_parallel_agent() -> StateGraph:
    """构建并行执行 Agent"""
    workflow = StateGraph(ParallelState)

    workflow.add_node("research", research_task)
    workflow.add_node("calculation", calculation_task)
    workflow.add_node("code", code_task)
    workflow.add_node("aggregate", aggregate_node)

    workflow.add_edge(START, "research")
    workflow.add_edge(START, "calculation")
    workflow.add_edge(START, "code")

    # 所有并行任务完成后聚合
    workflow.add_edge("research", "aggregate")
    workflow.add_edge("calculation", "aggregate")
    workflow.add_edge("code", "aggregate")

    workflow.add_edge("aggregate", END)

    return workflow.compile()


# ======================
# Pattern 4: Sequential Pipeline Pattern
# 流水线式处理，每个 Agent 处理后传递给下一个
# ======================

class PipelineState(TypedDict):
    messages: Annotated[list, operator.add]
    current_stage: str  # 当前阶段
    stage_output: str  # 当前阶段输出
    history: list[str]  # 处理历史


class Stage1State(TypedDict):
    messages: Annotated[list, operator.add]
    output: str


class Stage2State(TypedDict):
    messages: Annotated[list, operator.add]
    stage1_output: str
    output: str


class Stage3State(TypedDict):
    messages: Annotated[list, operator.add]
    stage1_output: str
    stage2_output: str
    output: str


def pipeline_stage1(state: Stage1State) -> Stage1State:
    """流水线 Stage1: 问题理解和规划"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""分析以下用户问题，理解用户意图，并制定处理计划。

问题: {last_message}

输出格式：
理解: 用户想要做什么
计划: 简要的处理步骤（1-2句）"""

    response = default_model.invoke(prompt)
    return {"output": response.content}


def pipeline_stage2(state: Stage2State) -> Stage2State:
    """流水线 Stage2: 信息检索"""
    from app.agents.model.model_clients import default_model

    stage1 = state.get("stage1_output", "")

    llm = default_model.bind_tools([search_news, search_web])
    response = llm.invoke([
        HumanMessage(content=f"基于以下分析结果检索相关信息:\n{stage1}")
    ])

    result = response.content
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in [search_news, search_web]:
                if t.name == tc["name"]:
                    result += "\n" + t.invoke(tc["args"])

    return {"output": result}


def pipeline_stage3(state: Stage3State) -> Stage3State:
    """流水线 Stage3: 综合回答"""
    from app.agents.model.model_clients import default_model

    stage1 = state.get("stage1_output", "")
    stage2 = state.get("stage2_output", "")

    prompt = f"""基于以下处理结果生成最终回答：

[理解与计划]
{stage1}

[检索结果]
{stage2}

请生成最终、完整的回答。"""

    response = default_model.invoke(prompt)
    return {"output": response.content}


def build_pipeline_agent() -> StateGraph:
    """构建流水线 Agent"""
    workflow = StateGraph(Stage3State)

    workflow.add_node("stage1", pipeline_stage1)
    workflow.add_node("stage2", pipeline_stage2)
    workflow.add_node("stage3", pipeline_stage3)

    workflow.add_edge(START, "stage1")
    workflow.add_edge("stage1", "stage2")
    workflow.add_edge("stage2", "stage3")
    workflow.add_edge("stage3", END)

    return workflow.compile()


# ======================
# Pattern 5: Supervisor with Handoff
# 支持 Agent 间转交的协调模式
# ======================

class HandoffState(TypedDict):
    messages: Annotated[list, operator.add]
    current_agent: str  # 当前处理的 Agent
    transfer_log: list[str]  # 转交记录


def researcher_handoff(state: HandoffState) -> HandoffState:
    """Researcher Agent"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""你是一个专业的研究员，负责搜索和整理信息。

当前任务: {last_message}

你完成研究后，判断是否需要转交给其他 Agent：
- 如果需要计算 → 转交给 "calculator"，格式: HANDOVER: calculator
- 如果需要执行代码 → 转交给 "coder"，格式: HANDOVER: coder
- 如果任务完成 → 转交给 "supervisor"，格式: HANDOVER: supervisor

先用工具搜索相关信息，然后做出转交决定。"""

    llm = default_model.bind_tools([search_news, search_web])
    response = llm.invoke([HumanMessage(content=prompt)])

    result = response.content
    next_agent = "supervisor"

    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in [search_news, search_web]:
                if t.name == tc["name"]:
                    result += "\n" + t.invoke(tc["args"])

    # 检查是否需要转交
    if "HANDOVER:" in response.content:
        for line in response.content.split("\n"):
            if "HANDOVER:" in line:
                next_agent = line.split("HANDOVER:")[1].strip()
                break

    return {
        "current_agent": "researcher",
        "transfer_log": state.get("transfer_log", []) + [f"researcher → {next_agent}"]
    }


def calculator_handoff(state: HandoffState) -> HandoffState:
    """Calculator Agent"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""你是一个专业的计算员，负责数学计算。

当前任务: {last_message}

你完成计算后，判断是否需要转交给其他 Agent：
- 如果需要更多信息 → 转交给 "researcher"，格式: HANDOVER: researcher
- 如果需要执行代码 → 转交给 "coder"，格式: HANDOVER: coder
- 如果任务完成 → 转交给 "supervisor"，格式: HANDOVER: supervisor

先用工具进行计算，然后做出转交决定。"""

    llm = default_model.bind_tools([calculator])
    response = llm.invoke([HumanMessage(content=prompt)])

    result = response.content
    next_agent = "supervisor"

    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in [calculator]:
                if t.name == tc["name"]:
                    result += "\n" + t.invoke(tc["args"])

    if "HANDOVER:" in response.content:
        for line in response.content.split("\n"):
            if "HANDOVER:" in line:
                next_agent = line.split("HANDOVER:")[1].strip()
                break

    return {
        "current_agent": "calculator",
        "transfer_log": state.get("transfer_log", []) + [f"calculator → {next_agent}"]
    }


def coder_handoff(state: HandoffState) -> HandoffState:
    """Coder Agent"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""你是一个专业的程序员，负责编写和执行代码。

当前任务: {last_message}

你完成编码后，判断是否需要转交给其他 Agent：
- 如果需要搜索信息 → 转交给 "researcher"，格式: HANDOVER: researcher
- 如果需要计算 → 转交给 "calculator"，格式: HANDOVER: calculator
- 如果任务完成 → 转交给 "supervisor"，格式: HANDOVER: supervisor

先用工具执行代码，然后做出转交决定。"""

    llm = default_model.bind_tools([code_executor])
    response = llm.invoke([HumanMessage(content=prompt)])

    result = response.content
    next_agent = "supervisor"

    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            for t in [code_executor]:
                if t.name == tc["name"]:
                    result += "\n" + t.invoke(tc["args"])

    if "HANDOVER:" in response.content:
        for line in response.content.split("\n"):
            if "HANDOVER:" in line:
                next_agent = line.split("HANDOVER:")[1].strip()
                break

    return {
        "current_agent": "coder",
        "transfer_log": state.get("transfer_log", []) + [f"coder → {next_agent}"]
    }


def supervisor_handoff(state: HandoffState) -> HandoffState:
    """Supervisor Agent - 初始协调"""
    from app.agents.model.model_clients import default_model

    last_message = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""你是一个协调者，负责决定将任务交给哪个专业 Agent 处理。

用户请求: {last_message}

决定下一步交给哪个 Agent：
- researcher: 搜索和检索信息
- calculator: 数学计算
- coder: 编写和执行代码

只输出 "HANDOVER: <agent_name>"，例如 "HANDOVER: researcher" """

    response = default_model.invoke(prompt)
    next_agent = "researcher"  # 默认

    if "HANDOVER:" in response.content:
        for line in response.content.split("\n"):
            if "HANDOVER:" in line:
                next_agent = line.split("HANDOVER:")[1].strip()
                break

    return {
        "current_agent": "supervisor",
        "transfer_log": state.get("transfer_log", []) + [f"supervisor → {next_agent}"]
    }


def should_continue_handoff(state: HandoffState) -> Literal["researcher", "calculator", "coder", "supervisor", "finish"]:
    """根据当前 Agent 和 transfer_log 决定下一步"""
    current = state.get("current_agent", "supervisor")
    log = state.get("transfer_log", [])

    if not log:
        return current

    last_transfer = log[-1]
    next_agent = last_transfer.split(" → ")[-1]

    if next_agent == "supervisor":
        return "finish"

    return next_agent


def build_handoff_agent() -> StateGraph:
    """构建支持转交的 Agent"""
    workflow = StateGraph(HandoffState)

    workflow.add_node("researcher", researcher_handoff)
    workflow.add_node("calculator", calculator_handoff)
    workflow.add_node("coder", coder_handoff)
    workflow.add_node("supervisor", supervisor_handoff)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        should_continue_handoff,
        {"researcher": "researcher", "calculator": "calculator", "coder": "coder", "finish": END}
    )

    workflow.add_conditional_edges(
        "researcher",
        should_continue_handoff,
        {"researcher": "researcher", "calculator": "calculator", "coder": "coder", "supervisor": "supervisor", "finish": END}
    )

    workflow.add_conditional_edges(
        "calculator",
        should_continue_handoff,
        {"researcher": "researcher", "calculator": "calculator", "coder": "coder", "supervisor": "supervisor", "finish": END}
    )

    workflow.add_conditional_edges(
        "coder",
        should_continue_handoff,
        {"researcher": "researcher", "calculator": "calculator", "coder": "coder", "supervisor": "supervisor", "finish": END}
    )

    return workflow.compile()


# ======================
# 测试入口
# ======================

def test_supervisor_pattern():
    """测试 Supervisor Pattern"""
    print("\n" + "=" * 60)
    print("Pattern 1: Supervisor Pattern")
    print("=" * 60)

    graph = build_supervisor_agent()

    print("\n--- 输入: 搜索 AI 新闻并计算 100+200 ---\n")

    for event in graph.stream(
        {"messages": [HumanMessage(content="搜索 AI 新闻并计算 100+200")], "next_action": "", "worker_result": ""},
        stream_mode="values"
    ):
        if "next_action" in event and event["next_action"]:
            print(f"[SUPERVISOR 决策] → {event['next_action']}")
        if "worker_result" in event and event["worker_result"]:
            print(f"[WORKER 结果] {event['worker_result'][:150]}...")
        print()


def test_hierarchical_pattern():
    """测试 Hierarchical Pattern"""
    print("\n" + "=" * 60)
    print("Pattern 2: Hierarchical Pattern")
    print("=" * 60)

    graph = build_hierarchical_agent()

    print("\n--- 输入: 分析 AI 发展趋势 ---\n")

    for event in graph.stream(
        {"messages": [HumanMessage(content="分析 AI 发展趋势")], "task_type": "", "sub_tasks": [], "results": []},
        stream_mode="values"
    ):
        if "task_type" in event and event["task_type"]:
            print(f"[MANAGER 任务类型] {event['task_type']}")
        if "sub_tasks" in event and event["sub_tasks"]:
            print(f"[MANAGER 子任务] {event['sub_tasks']}")
        if "result" in event and event["result"]:
            print(f"[WORKER 结果] {event['result'][:150]}...")
        print()


def test_parallel_pattern():
    """测试 Parallel Pattern"""
    print("\n" + "=" * 60)
    print("Pattern 3: Parallel Execution Pattern")
    print("=" * 60)

    graph = build_parallel_agent()

    print("\n--- 输入: 关于 GPT-5 的新闻，并计算 50*20 ---\n")

    for event in graph.stream(
        {"messages": [HumanMessage(content="关于 GPT-5 的新闻，并计算 50*20")],
         "research_result": "", "calculation_result": "", "code_result": "", "final_response": ""},
        stream_mode="values"
    ):
        if "research_result" in event and event["research_result"]:
            print(f"[研究] {event['research_result'][:100]}...")
        if "calculation_result" in event and event["calculation_result"]:
            print(f"[计算] {event['calculation_result']}")
        if "code_result" in event and event["code_result"]:
            print(f"[代码] {event['code_result'][:100]}...")
        if "final_response" in event and event["final_response"]:
            print(f"[最终回答] {event['final_response'][:200]}...")
        print()


def test_pipeline_pattern():
    """测试 Pipeline Pattern"""
    print("\n" + "=" * 60)
    print("Pattern 4: Sequential Pipeline Pattern")
    print("=" * 60)

    graph = build_pipeline_agent()

    print("\n--- 输入: 什么是 LangGraph? ---\n")

    for event in graph.stream(
        {"messages": [HumanMessage(content="什么是 LangGraph?")], "stage1_output": "", "stage2_output": "", "output": ""},
        stream_mode="values"
    ):
        if "output" in event and event["output"]:
            print(f"[{event.get('stage1_output', 'Stage1') and 'Stage1' or 'Stage'}] {event['output'][:150]}...")
        print()


def test_handoff_pattern():
    """测试 Handoff Pattern"""
    print("\n" + "=" * 60)
    print("Pattern 5: Supervisor with Handoff Pattern")
    print("=" * 60)

    graph = build_handoff_agent()

    print("\n--- 输入: 搜索最新 AI 新闻，计算 1000/25 ---\n")

    for event in graph.stream(
        {"messages": [HumanMessage(content="搜索最新 AI 新闻，计算 1000/25")],
         "current_agent": "", "transfer_log": []},
        stream_mode="values"
    ):
        if "current_agent" in event and event["current_agent"]:
            print(f"[当前 Agent] {event['current_agent']}")
        if "transfer_log" in event and event["transfer_log"]:
            print(f"[转交记录] {' → '.join(event['transfer_log'])}")
        print()


if __name__ == "__main__":
    print("=" * 60)
    print("多 Agent 协作模式测试")
    print("=" * 60)

    # 测试所有模式
    test_supervisor_pattern()
    test_hierarchical_pattern()
    test_parallel_pattern()
    test_pipeline_pattern()
    test_handoff_pattern()

    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
