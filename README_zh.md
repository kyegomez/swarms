# Swarms 多智能体框架

<p align="left">
  <a href="https://swarms.ai">
    <img src="https://raw.githubusercontent.com/kyegomez/swarms/master/images/swarms_banner.svg" width="100%" alt="Swarms">
  </a>
</p>

<p align="left">
  <a href="https://swarms.ai"><img src="https://img.shields.io/badge/%E5%AE%98%E7%BD%91-%E8%AE%BF%E9%97%AE-DC0202?style=for-the-badge&labelColor=2B2B2B&color=DC0202&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyMzIgMjA2IiBmaWxsPSIjZmZmIj48cGF0aCBkPSJNNzcgMTAzbDIwLTM0aDM4bDIwIDM0LTIwIDM0aC0zOHpNMzggMzVsMjAtMzRoMzhsMjAgMzQtMjAgMzRoLTM4ek0xMTYgMzVsMjAtMzRoMzhsMjAgMzQtMjAgMzRoLTM4ek0wIDEwM2wyMC0zNGgzOGwyMCAzNC0yMCAzNGgtMzh6TTE1NCAxMDNsMjAtMzRoMzhsMjAgMzQtMjAgMzRoLTM4ek0zOCAxNzFsMjAtMzRoMzhsMjAgMzQtMjAgMzRoLTM4ek0xMTYgMTcxbDIwLTM0aDM4bDIwIDM0LTIwIDM0aC0zOHoiLz48L3N2Zz4%3D&logoColor=white" alt="官网"></a>
  <a href="https://docs.swarms.world"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E9%98%85%E8%AF%BB-2563EB?style=for-the-badge&labelColor=2B2B2B&color=2563EB&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuNCI%2BPHBhdGggZD0iTTEyIDZDOSA0IDUgNCAyIDV2MTRjMy0xIDctMSAxMCAxIDMtMiA3LTIgMTAtMVY1Yy0zLTEtNy0xLTEwIDF2MTQiLz48L3N2Zz4%3D&logoColor=white" alt="文档"></a>
  <a href="https://swarms.world"><img src="https://img.shields.io/badge/%E5%B8%82%E5%9C%BA-%E6%B5%8F%E8%A7%88-7C3AED?style=for-the-badge&labelColor=2B2B2B&color=7C3AED&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuNCI%2BPHBhdGggZD0iTTQgOGgxNmwxIDEzSDN6TTggMTFWN2E0IDQgMCAwIDEgOCAwdjQiLz48L3N2Zz4%3D&logoColor=white" alt="市场"></a>
  <a href="./README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-English-0D9488?style=for-the-badge&labelColor=2B2B2B&color=0D9488&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuNCI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48cGF0aCBkPSJNMiAxMmgyME0xMiAyYy02IDYtNiAxNCAwIDIwIDYtNiA2LTE0IDAtMjAiLz48L3N2Zz4%3D&logoColor=white" alt="English"></a>
</p>

<p align="left">
  <a href="https://pypi.org/project/swarms/"><img src="https://img.shields.io/pypi/v/swarms?label=Version&style=for-the-badge&labelColor=2B2B2B&color=EA580C&logo=python&logoColor=white" alt="Version"></a>
  <a href="https://pypi.org/project/swarms/"><img src="https://img.shields.io/pypi/dm/swarms?label=Downloads&style=for-the-badge&labelColor=2B2B2B&color=16A34A&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuNCI%2BPHBhdGggZD0iTTEyIDN2MTJNNiAxMGw2IDYgNi02TTQgMjFoMTYiLz48L3N2Zz4%3D&logoColor=white" alt="Downloads"></a>
  <a href="https://twitter.com/swarms_corp/"><img src="https://img.shields.io/badge/Twitter-Follow-1D9BF0?style=for-the-badge&labelColor=2B2B2B&color=1D9BF0&logo=x&logoColor=white" alt="Twitter"></a>
  <a href="https://discord.gg/EamjgSaEQf"><img src="https://img.shields.io/badge/Discord-Join-5865F2?style=for-the-badge&labelColor=2B2B2B&color=5865F2&logo=discord&logoColor=white" alt="Discord"></a>
</p>

## 概述

>
> Swarms：企业级、可直接投入生产的多智能体编排框架

使用 Swarms Python 构建、部署和扩展高性能多智能体系统。它是一个快速、灵活、经过优化的智能体框架，为顺序、并发和分层架构提供可直接投入生产的运行框架，与主流框架无缝兼容，并集成了 MCP、x402 和 skills。

## 安装

```bash
# pip
$ pip3 install -U swarms

# uv (recommended): https://github.com/astral-sh/uv
$ uv pip install swarms

# poetry
$ poetry add swarms
```

### 从源码安装

```bash
# Clone the repository
$ git clone https://github.com/kyegomez/swarms.git
$ cd swarms
$ pip install -r requirements.txt
```

### 使用 `swarms[fast]` 加速模型调用和图

`swarms[fast]` 提供两项可选的加速：

- [RouteHub](https://github.com/The-Swarm-Corporation/RouteHub)：即插即用的 LLM 网关，让模型调用更快，无需修改代码。如需切换回 litellm，请设置 `SWARMS_LLM_BACKEND=litellm`。
- [rustworkx](https://github.com/Qiskit/rustworkx)：用 Rust 编写的图计算库，让 `GraphWorkflow` 的图运行更快。通过 `GraphWorkflow(backend="rustworkx")` 启用。

```bash
$ pip3 install -U "swarms[fast]"
```


### 使用 Docker

官方镜像 [`swarmscorp/swarms`](https://hub.docker.com/r/swarmscorp/swarms) 发布在 Docker Hub 上，基于 Python 3.13，已安装 swarms 及其 CLI，支持 `linux/amd64` 和 `linux/arm64`。

```bash
# Pull the image
$ docker pull swarmscorp/swarms:latest

# Run a script from the current directory, passing your API key from the shell
$ docker run --rm -e OPENAI_API_KEY -v "$PWD:/app" swarmscorp/swarms python agent.py

# Open a Python shell with swarms installed
$ docker run -it --rm -e OPENAI_API_KEY swarmscorp/swarms
```

如需自行构建镜像，请在仓库根目录运行 `docker build -t swarms .`。

---

## 环境配置

[点击这里了解更多环境配置信息](https://docs.swarms.world/environment-setup)

```
OPENAI_API_KEY=""
WORKSPACE_DIR="agent_workspace"
ANTHROPIC_API_KEY=""
GROQ_API_KEY=""
SWARMS_TELEMETRY_ON
```


### 你的第一个智能体

**Agent（智能体）** 是 swarm 的基本构建单元，是一个由 LLM + 工具 + 记忆驱动的自主实体。[点击这里了解更多](https://docs.swarms.world/api/agent)

```python
from swarms import Agent

# Initialize a new agent
agent = Agent(
    model_name="gpt-5.4", # Specify the LLM
    max_loops="auto",              # Set the number of interactions
    interactive=True,         # Enable interactive mode for real-time feedback
    temperature=None,
)

# Run the agent with a task
agent.run("What are the key benefits of using a multi-agent system?")
```

### 使用 `max_loops="auto"` 的自主智能体

设置 `max_loops="auto"` 后，智能体会自行判断任务何时完成：它会持续推理和行动，直到满足停止条件，而不是在固定的迭代次数后停止。对于步骤数无法预先确定的开放式、多步骤任务，推荐使用这种模式。

```python
from swarms import Agent

agent = Agent(
    agent_name="Autonomous-Research-Agent",
    agent_description="An autonomous agent that conducts multi-step research independently.",
    system_prompt=(
        "You are an autonomous research agent. Break down complex tasks into steps, "
        "execute each step thoroughly, and signal completion only when the full task is done."
    ),
    model_name="gpt-5.4",
    max_loops="auto",       # Agent decides when it's done; no fixed iteration cap
    autosave=True,
    verbose=True,
)

# The agent will keep looping (planning, executing, and reflecting) until it
# determines the task is fully complete.
result = agent.run(
    "Research the current state of quantum computing, identify the top three "
    "hardware approaches, and summarize the key challenges each faces."
)
print(result)
```

对于开放式研究、反复打磨，或步骤数取决于中间结果的任务，请使用 `max_loops="auto"`。对于对延迟或成本敏感的生产流水线，以及步骤数明确的任务，请使用固定的 `max_loops` 值。

## MCP 集成

设置 `mcp_url` 或 `mcp_urls`，智能体即可使用一个或多个 [MCP](https://modelcontextprotocol.io) 服务器上的工具。像 [DeepWiki](https://mcp.deepwiki.com/mcp) 这样的公开服务器开箱即用。

```python
from swarms import Agent

agent = Agent(
    agent_name="MCP-Agent",
    model_name="claude-sonnet-5",
    mcp_url="https://mcp.deepwiki.com/mcp",
    max_loops=1,
    temperature=None,
    max_tokens=16_000,
    reasoning_effort=None,
)

print(
    agent.run(
        "Use your tools to explain what the kyegomez/swarms repository does."
    )
)
```

### 将智能体作为 MCP 服务器提供

反过来也可以。`MCPDeployer` 能把任意智能体或任意 swarm 变成一个 MCP 服务器，供其他智能体和 MCP 宿主调用，并在前面加上一层鉴权。每个目标对应一个工具；传入列表或字典即可在一个服务器上提供多个目标。[查看 MCPDeployer 示例](examples/mcp/mcp_deployer/)

```python
from swarms import Agent, MCPDeployer

researcher = Agent(
    agent_name="Researcher",
    agent_description="Answers research questions with a short summary.",
    model_name="gpt-5.4",
    max_loops=1,
)

# Serves http://127.0.0.1:8000/mcp as the tool "researcher".
MCPDeployer(researcher, api_keys=["sk-local-dev"], port=8000).run()
```

任何其他智能体只需指向该 URL 并附上密钥即可使用它：

```python
from swarms import Agent
from swarms.schemas.mcp_schemas import MCPConnection

client = Agent(
    agent_name="Client",
    model_name="gpt-5.4",
    mcp_url=MCPConnection(url="http://127.0.0.1:8000/mcp", api_key="sk-local-dev"),
    max_loops=2,
)
client.run("Use the researcher tool to summarise the state of solid-state batteries.")
```

### 你的第一个 Swarm：多智能体协作

一个 **Swarm** 由多个协同工作的智能体组成。下面的示例将一个研究智能体和一个写作智能体串联起来，生成一篇博客文章。[了解更多关于 SequentialWorkflow 的信息](https://docs.swarms.world/api/sequential-workflow)

```python
from swarms import Agent, SequentialWorkflow

# Agent 1: The Researcher
researcher = Agent(
    agent_name="Researcher",
    system_prompt="Your job is to research the provided topic and provide a detailed summary.",
    model_name="gpt-5.4",
)

# Agent 2: The Writer
writer = Agent(
    agent_name="Writer",
    system_prompt="Your job is to take the research summary and write a beautiful, engaging blog post about it.",
    model_name="gpt-5.4",
)

# Create a sequential workflow where the researcher's output feeds into the writer's input
workflow = SequentialWorkflow(agents=[researcher, writer])

# Run the workflow on a task
final_post = workflow.run("The history and future of artificial intelligence")
print(final_post)

```

-----

## 可用的多智能体架构

`swarms` 提供了多种强大的预置多智能体架构，让你能够以不同方式编排智能体。针对具体问题选择合适的结构，即可构建高效、可靠的生产系统。

| **架构** | **说明** | **适用场景** |
|---|---|---|
| **[SequentialWorkflow](https://docs.swarms.world/api/sequential-workflow)** | 智能体按线性链条执行任务；前一个智能体的输出作为下一个智能体的输入。 | 数据转换流水线、报告生成等按步骤进行的流程。 |
| **[ConcurrentWorkflow](https://docs.swarms.world/api/concurrent-workflow)** | 智能体同时运行任务，以获得最高效率。 | 批处理、并行数据分析等高吞吐量任务。 |
| **[AgentRearrange](https://docs.swarms.world/api/agent-rearrange)** | 动态映射智能体之间的复杂关系（例如 `a -> b, c`）。 | 灵活、自适应的工作流，任务分发和动态路由。 |
| **[GraphWorkflow](https://docs.swarms.world/api/graph-workflow)** | 将智能体编排为有向无环图（DAG）中的节点。 | 依赖关系复杂的项目，例如软件构建。 |
| **[MixtureOfAgents (MoA)](https://docs.swarms.world/api/mixture-of-agents)** | 并行调用多个专家智能体，并综合它们的输出。 | 复杂问题求解，通过协作达到最先进的效果。 |
| **[GroupChat](https://docs.swarms.world/api/group-chat)** | 智能体通过对话界面协作并做出决策。 | 实时协作决策、谈判和头脑风暴。 |
| **[ForestSwarm](https://docs.swarms.world/api/forest-swarm)** | 为给定任务动态选择最合适的智能体或智能体树。 | 任务路由、按专长优化，以及复杂的决策树。 |
| **[HierarchicalSwarm](https://docs.swarms.world/api/hierarchical-swarm)** | 由一个主管（director）制定计划并将任务分发给专门的工作智能体。 | 复杂的项目管理、团队协调，以及带反馈循环的分层决策。 |
| **[HeavySwarm](https://docs.swarms.world/api/heavy-swarm)** | 通过专门的智能体（研究、分析、备选方案、验证）实现五阶段工作流，进行全面的任务分析。 | 复杂的研究与分析任务、金融分析、战略规划和综合报告。 |
| **[SwarmRouter](https://docs.swarms.world/api/swarm-router)** | 通用编排器，提供单一接口以动态选择并运行任意类型的 swarm。 | 简化复杂工作流、在 swarm 策略之间切换，以及统一的多智能体管理。 |

我们提供了 60 多种多智能体结构，[点击这里](https://docs.swarms.world)了解全部内容。

-----

### SequentialWorkflow

`SequentialWorkflow` 按严格顺序运行智能体，每个智能体都在前一个智能体的输出基础上继续工作。适用于步骤清晰、有先后顺序且相互依赖的流程。

```python
from swarms import Agent, SequentialWorkflow

researcher = Agent(
    agent_name="Researcher",
    system_prompt="Your job is to research the provided topic and provide a detailed summary.",
    model_name="gpt-5.4",
)

writer = Agent(
    agent_name="Writer",
    system_prompt="Your job is to take the research summary and write a beautiful, engaging blog post about it.",
    model_name="gpt-5.4",
)

workflow = SequentialWorkflow(agents=[researcher, writer])

final_post = workflow.run("The history and future of artificial intelligence")
print(final_post)
```

-----


### ConcurrentWorkflow

`ConcurrentWorkflow` 让多个智能体并行处理同一个任务。对于智能体之间互不依赖的高吞吐量工作，它能缩短执行时间。

```python
from swarms import Agent, ConcurrentWorkflow

market_analyst = Agent(
    agent_name="Market-Analyst",
    system_prompt="Analyze market trends and provide insights on the given topic.",
    model_name="gpt-5.4",
    max_loops=1,
)

financial_analyst = Agent(
    agent_name="Financial-Analyst", 
    system_prompt="Provide financial analysis and recommendations on the given topic.",
    model_name="gpt-5.4",
    max_loops=1,
)

risk_analyst = Agent(
    agent_name="Risk-Analyst",
    system_prompt="Assess risks and provide risk management strategies for the given topic.",
    model_name="gpt-5.4", 
    max_loops=1,
)

concurrent_workflow = ConcurrentWorkflow(
    agents=[market_analyst, financial_analyst, risk_analyst],
    max_loops=1,
)

results = concurrent_workflow.run(
    "Analyze the potential impact of AI technology on the healthcare industry"
)

print(results)
```

---

### AgentRearrange

受 `einsum` 启发，`AgentRearrange` 用简单的字符串语法定义智能体之间的关系：`->` 表示按顺序运行，`,` 表示并行运行。你可以用它以任意组合混合顺序步骤和并行步骤。[了解更多](https://docs.swarms.world/api/agent-rearrange)

```python
from swarms import Agent, AgentRearrange

researcher = Agent(agent_name="researcher", model_name="gpt-5.4")
writer = Agent(agent_name="writer", model_name="gpt-5.4")
editor = Agent(agent_name="editor", model_name="gpt-5.4")

flow = "researcher -> writer, editor"

rearrange_system = AgentRearrange(
    agents=[researcher, writer, editor],
    flow=flow,
)

outputs = rearrange_system.run("Analyze the impact of AI on modern cinema.")
print(outputs)
```


### GraphWorkflow

`GraphWorkflow` 将智能体作为有向无环图（DAG）中的节点运行，每条边代表一个依赖关系，相互独立的分支会并行运行。适用于扇出/扇入、菱形模式，或任何不是简单直线或并行批次的结构。[了解更多关于 GraphWorkflow 的信息](https://docs.swarms.world/api/graph-workflow)

```python
from swarms import Agent, GraphWorkflow

researcher = Agent(agent_name="Researcher", system_prompt="Research the topic and list the key findings.", model_name="gpt-5.4")
writer = Agent(agent_name="Writer", system_prompt="Write a clear article from the research.", model_name="gpt-5.4")
reviewer = Agent(agent_name="Reviewer", system_prompt="Review the article for accuracy and clarity.", model_name="gpt-5.4")

workflow = GraphWorkflow()
workflow.add_nodes([researcher, writer, reviewer])
workflow.add_edge(researcher, writer)
workflow.add_edge(writer, reviewer)

print(workflow.run("Write a short article on the rise of small language models."))
```

----

### SwarmRouter：通用 Swarm 编排器

`SwarmRouter` 提供单一接口来运行任意类型的 swarm。修改 `swarm_type`（例如改为 `"ConcurrentWorkflow"` 或 `"HierarchicalSwarm"`），即可用不同的策略运行同一组智能体。[阅读完整文档](https://docs.swarms.world/api/swarm-router)

```python
from swarms import Agent, SwarmRouter

writer = Agent(agent_name="Writer", system_prompt="You are a creative writer.", model_name="gpt-5.4")
editor = Agent(agent_name="Editor", system_prompt="You are an expert editor for stories.", model_name="gpt-5.4")

router = SwarmRouter(
    agents=[writer, editor],
    swarm_type="SequentialWorkflow",
)

print(router.run("Write a short story about a robot who discovers music."))
```

-------

### AutoSwarmBuilder：自动生成智能体

`AutoSwarmBuilder` 根据你的任务描述生成专门的智能体、它们的提示词以及工作流。适用于快速原型开发，或在不逐个手动配置智能体的情况下组建团队。[了解更多关于 AutoSwarmBuilder 的信息](https://docs.swarms.world/api/auto-swarm-builder)

```python
from swarms import AutoSwarmBuilder
import json

swarm = AutoSwarmBuilder(
    name="My Swarm",
    description="A swarm of agents",
    verbose=True,
    max_loops=1,
    model_name="gpt-5.4",
)

result = swarm.run(
    task="Create an accounting team to analyze crypto transactions, "
         "there must be 5 agents in the team with extremely extensive prompts. "
         "Make the prompts extremely detailed and specific and long and comprehensive. "
         "Make sure to include all the details of the task in the prompts."
)

print(json.dumps(result, indent=4))
```

-------

### MixtureOfAgents (MoA)

`MixtureOfAgents` 将任务并行发送给多个专家智能体，然后由一个聚合智能体将它们的输出综合为一个最终答案。[点击这里了解更多](https://docs.swarms.world/examples/mixture-of-agents-example)

```python
from swarms import Agent, MixtureOfAgents

financial_analyst = Agent(agent_name="FinancialAnalyst", system_prompt="Analyze financial data.", model_name="gpt-5.4")
market_analyst = Agent(agent_name="MarketAnalyst", system_prompt="Analyze market trends.", model_name="gpt-5.4")
risk_analyst = Agent(agent_name="RiskAnalyst", system_prompt="Analyze investment risks.", model_name="gpt-5.4")

aggregator = Agent(
    agent_name="InvestmentAdvisor",
    system_prompt="Synthesize the financial, market, and risk analyses to provide a final investment recommendation.",
    model_name="gpt-5.4"
)

moa_swarm = MixtureOfAgents(
    agents=[financial_analyst, market_analyst, risk_analyst],
    aggregator_agent=aggregator,
)

recommendation = moa_swarm.run("Should we invest in NVIDIA stock right now?")
print(recommendation)
```

----

### GroupChat

在 `GroupChat` 中，每个智能体每轮都会用一个分数来竞价，表示自己有多想发言；分数高于 `threshold` 且最高的智能体会发布它的回复。当没有智能体的分数超过 `threshold`，或已发布 `max_loops` 条消息时，群聊结束。每个智能体都必须带有 `RESPOND_TOOL` 才能参与竞价。

```python
from swarms import Agent, GroupChat, RESPOND_TOOL

tech_optimist = Agent(
    agent_name="TechOptimist",
    system_prompt="Argue for the benefits of AI in society.",
    model_name="gpt-5.4",
    max_loops=1,
    persistent_memory=False,
    tools_list_dictionary=[RESPOND_TOOL],
)
tech_critic = Agent(
    agent_name="TechCritic",
    system_prompt="Argue against the unchecked advancement of AI.",
    model_name="gpt-5.4",
    max_loops=1,
    persistent_memory=False,
    tools_list_dictionary=[RESPOND_TOOL],
)

chat = GroupChat(
    agents=[tech_optimist, tech_critic],
    max_loops=10,
    threshold=0.5,
)

result = chat.run("Let's discuss the societal impact of artificial intelligence.")
print(result)
```

----

### HierarchicalSwarm

在 `HierarchicalSwarm` 中，主管（director）智能体制定计划，并将任务分配给专门的工作智能体。随后主管会审查它们的结果，并可在多轮循环中下达新的指令。

```python
from swarms import Agent, HierarchicalSwarm

content_strategist = Agent(
    agent_name="Content-Strategist",
    system_prompt="You are a senior content strategist. Develop comprehensive content strategies, editorial calendars, and content roadmaps.",
    model_name="gpt-5.4"
)

creative_director = Agent(
    agent_name="Creative-Director", 
    system_prompt="You are a creative director. Develop compelling advertising concepts, visual directions, and campaign creativity.",
    model_name="gpt-5.4"
)

seo_specialist = Agent(
    agent_name="SEO-Specialist",
    system_prompt="You are an SEO expert. Conduct keyword research, optimize content, and develop organic growth strategies.",
    model_name="gpt-5.4"
)

brand_strategist = Agent(
    agent_name="Brand-Strategist",
    system_prompt="You are a brand strategist. Develop brand positioning, identity systems, and market differentiation strategies.",
    model_name="gpt-5.4"
)

marketing_swarm = HierarchicalSwarm(
    name="Marketing-Team-Swarm",
    description="A comprehensive marketing team with specialized agents coordinated by a director",
    agents=[content_strategist, creative_director, seo_specialist, brand_strategist],
    max_loops=2,
    verbose=True
)

result = marketing_swarm.run(
    "Develop a comprehensive marketing strategy for a new SaaS product launch. "
    "The product is a project management tool targeting small to medium businesses. "
    "Coordinate the team to create content strategy, creative campaigns, SEO optimization, "
    "and brand positioning that work together cohesively."
)

print(result)
```

---

### HeavySwarm

受 Grok Heavy 启发，`HeavySwarm` 会针对任务生成问题，并行运行专门负责研究、分析、备选方案和验证的智能体，再综合它们的发现。下面的示例使用了 `swarms-tools` 中的 `exa_search`（`pip install swarms-tools`）。[了解更多关于 HeavySwarm 的信息](https://docs.swarms.world/api/heavy-swarm)

```python
from swarms import HeavySwarm

from swarms_tools import exa_search

swarm = HeavySwarm(
    name="Gold ETF Research Team",
    description="A team of agents that research the best gold ETFs",
    worker_model_name="claude-sonnet-4-20250514",
    show_dashboard=True,
    question_agent_model_name="gpt-5.4",
    agent_prints_on=False,
    worker_tools=[exa_search],
)

prompt = (
    "Find the best 3 gold ETFs. For each ETF, provide the ticker symbol, "
    "full name, current price, expense ratio, assets under management, and "
    "a brief explanation of why it is considered among the best. Present the information "
    "in a clear, structured format suitable for investors. Scrape the data from the web. "
)

out = swarm.run(prompt)
print(out)
```

---

### 社交算法（Social Algorithms）

**社交算法** 让你可以定义智能体之间的自定义通信模式。你只需传入一个可调用对象，由它决定哪个智能体与哪个智能体对话，以及对话的顺序。[了解更多关于社交算法的信息](https://docs.swarms.world/api/social-algorithms)

```python
from swarms import Agent, SocialAlgorithms

def research_analysis_synthesis_algorithm(agents, task, **kwargs):
    research_result = agents[0].run(f"Research: {task}")
    analysis = agents[1].run(f"Analyze this research: {research_result}")
    synthesis = agents[2].run(f"Synthesize: {research_result} + {analysis}")
    return {
        "research": research_result,
        "analysis": analysis,
        "synthesis": synthesis
    }

researcher = Agent(
  agent_name="Researcher",
  agent_description="Expert in comprehensive research and information gathering.",
  model_name="gpt-5.4"
)
analyst = Agent(
  agent_name="Analyst",
  agent_description="Specialist in analyzing and interpreting data.",
  model_name="gpt-5.4"
)
synthesizer = Agent(
  agent_name="Synthesizer",
  agent_description="Focused on synthesizing and integrating research insights.",
  model_name="gpt-5.4"
)

social_alg = SocialAlgorithms(
    name="Research-Analysis-Synthesis",
    agents=[researcher, analyst, synthesizer],
    social_algorithm=research_analysis_synthesis_algorithm,
    verbose=True
)

result = social_alg.run("The impact of AI on healthcare")
print(result)
```

---

## 文档

完整文档位于 **[docs.swarms.world](https://docs.swarms.world)**。下面是使用 Swarms 进行开发时最有用的资源，既适合人类阅读，也适合 AI 编程助手使用。

| 资源 | 链接 | 用途 |
|---|---|---|
| **主文档** | [docs.swarms.world](https://docs.swarms.world) | 指南、API 参考、教程 |
| **`llms.txt`（可供 LLM 摄取的文档）** | [docs.swarms.world/llms.txt](https://docs.swarms.world/llms.txt) | 整套文档的单一机器可读索引，专为 LLM 和 AI IDE（Cursor、Claude Code 等）一次性获取而格式化 |
| **文档 MCP 服务器** | `https://docs.swarms.world/mcp` | 一个[模型上下文协议](https://modelcontextprotocol.io)服务器，让助手可以搜索和阅读最新文档。参见[在 AI 编程助手中使用 Swarms](#在-ai-编程助手中使用-swarms) |
| **MCP 集成指南** | [docs.swarms.world/integrations/mcp](https://docs.swarms.world/integrations/mcp) | 如何将 Swarms `Agent` 连接到任意 MCP 服务器、自动发现其工具，并在 swarm 中调用 |
| **API 参考** | [docs.swarms.world/api](https://docs.swarms.world/api) | `Agent`、`SequentialWorkflow`、`ConcurrentWorkflow`、`AgentRearrange`、`GraphWorkflow`、`SwarmRouter` 以及每一种多智能体架构的逐类参考 |
| **环境设置** | [docs.swarms.world/environment-setup](https://docs.swarms.world/environment-setup) | API 密钥、模型提供商和配置选项 |

> **给 AI 编程助手的提示：** 将你的工具（Claude Code、Cursor、Windsurf、Continue 等）指向 `https://docs.swarms.world/llms.txt`。它会一次性拉取整个文档索引，无需逐个问题查询即可写出地道的 Swarms 代码。

---

## 在 AI 编程助手中使用 Swarms

本仓库附带了 [`AGENTS.md`](./AGENTS.md) 和 [`CLAUDE.md`](./CLAUDE.md) 两份指南，教 AI 编程助手（Claude Code、Cursor、Codex、Copilot 等）如何使用 Swarms 进行开发，内容涵盖 `Agent` 原语、每一种多智能体架构、工具、流式输出、记忆和 MCP。

将 `CLAUDE.md` 复制到任何使用 `swarms` 的项目中（或将其软链接为 `AGENTS.md` / `.cursorrules`），你的助手从一开始就能写出地道的 Swarms 代码。

两个托管的 MCP 服务器可为助手提供实时的 Swarms 上下文，避免依赖可能早于某次重命名的训练数据：

| 服务器 | URL | 密钥 | 功能 |
|---|---|---|---|
| 文档 | `https://docs.swarms.world/mcp` | 无需 | 搜索和阅读最新文档 |
| 市场 | `https://swarms.world/mcp` | 调用时需要 Swarms API 密钥 | 搜索、阅读和发布 [swarms.world](https://swarms.world) 上的智能体、提示词和工具 |

整套文档也以纯文本形式提供：[docs.swarms.world/llms.txt](https://docs.swarms.world/llms.txt)（索引）和 [docs.swarms.world/llms-full.txt](https://docs.swarms.world/llms-full.txt)（全部页面）。

Claude Code：

```bash
claude mcp add --transport http swarms-docs https://docs.swarms.world/mcp
claude mcp add --transport http swarms-marketplace https://swarms.world/mcp \
  --header "Authorization: Bearer $SWARMS_API_KEY"
```

Cursor，在 `.cursor/mcp.json` 中：

```json
{
  "mcpServers": {
    "swarms-docs": { "url": "https://docs.swarms.world/mcp" },
    "swarms-marketplace": {
      "url": "https://swarms.world/mcp",
      "headers": { "Authorization": "Bearer ${env:SWARMS_API_KEY}" }
    }
  }
}
```

---

## 功能特性

Swarms 提供了一个全面的企业级多智能体基础设施平台，专为生产规模部署和与现有系统的无缝集成而设计。[点击这里了解更多 swarms 功能](https://docs.swarms.world/community/features)

| 类别 | 功能 | 收益 |
|----------|----------|-----------|
| **企业级架构** | • 可直接投入生产的基础设施<br>• 高可用系统<br>• 模块化微服务设计<br>• 全面的可观测性<br>• 向后兼容 | • 99.9%+ 的正常运行时间保证<br>• 降低运维开销<br>• 无缝集成遗留系统<br>• 增强的系统监控<br>• 零风险迁移路径 |
| **多智能体编排** | • 分层智能体 swarm<br>• 并行处理流水线<br>• 顺序工作流编排<br>• 基于图的智能体网络<br>• 动态智能体组合<br>• 智能体注册表管理 | • 复杂业务流程自动化<br>• 可扩展的任务分发<br>• 灵活的工作流适配<br>• 优化的资源利用<br>• 集中化的智能体治理<br>• 企业级智能体生命周期管理 |
| **企业级集成** | • 多模型提供商支持<br>• 自定义智能体开发框架<br>• 丰富的企业工具库<br>• 多种记忆系统<br>• 向后兼容 LangChain、AutoGen、CrewAI<br>• 标准化的 API 接口 | • 与供应商无关的架构<br>• 定制化解决方案开发<br>• 扩展功能集成<br>• 增强的知识管理<br>• 无缝的框架迁移<br>• 降低集成复杂度 |
| **企业级可扩展性** | • 并发多智能体处理<br>• 智能资源管理<br>• 负载均衡与自动扩缩容<br>• 水平扩展能力<br>• 性能优化<br>• 容量规划工具 | • 高吞吐量处理<br>• 高性价比的资源利用<br>• 按需弹性伸缩<br>• 线性的性能扩展<br>• 优化的响应时间<br>• 可预测的增长规划 |
| **开发者体验** | • 直观的企业级 API<br>• 全面的文档<br>• 活跃的企业社区<br>• CLI 与 SDK 工具<br>• IDE 集成支持<br>• 代码生成模板 | • 加速开发周期<br>• 降低学习曲线<br>• 专家社区支持<br>• 快速部署能力<br>• 提升开发者生产力<br>• 标准化的开发模式 |


## 支持的协议与集成

Swarms 与行业标准协议和开放规范无缝集成，为工具集成、支付处理、分布式智能体编排和模型互操作提供强大能力。

| 协议 | 说明 | 文档 |
|----------|-------------|---------------|
| **[MCP（模型上下文协议）](https://docs.swarms.world/integrations/mcp)** | 供 AI 智能体通过 MCP 服务器与外部工具和服务交互的标准化协议。支持动态工具发现与执行。 | [MCP 集成指南](https://docs.swarms.world/integrations/mcp) |
| **[A2A（Agent2Agent）](https://a2a-protocol.org)** | 开放协议，让基于不同框架构建的智能体能够相互发现和调用。`A2AServer` 通过公开的智能体卡片（agent card）和 `SendMessage` 端点对外提供任意智能体或 swarm，`A2AClient` 可调用任意远程 A2A 1.0 智能体。 | [A2A 示例](examples/a2a/) |
| **[X402](https://docs.swarms.world/examples/integrations/x402-payment)** | 面向 API 端点的加密货币支付协议。支持以按次付费模式将智能体商业化。 | [X402 快速入门](https://docs.swarms.world/examples/integrations/x402-payment) |
| **[Swarms 市场](https://swarms.world)** | 用于发现和分享可直接投入生产的提示词、智能体和工具的平台。支持从市场自动加载提示词，也支持直接从代码发布你自己的提示词。 | [市场教程](https://docs.swarms.world/integrations/marketplace) |
| **[Open Responses](https://www.openresponses.org/)** | 基于 OpenAI Responses API 的多提供商、可互操作 LLM 接口的开源规范与生态。提供统一的 schema 和工具，用于调用语言模型、流式返回结果和组合智能体工作流，与具体提供商无关。 | [Open Responses 官网](https://www.openresponses.org/) |
| **[Agent Skills](https://docs.swarms.world/agents/agent-skills)** | 由 Anthropic 提出的轻量级、基于 markdown 的格式，用于定义模块化、可复用的智能体能力。通过从简单的 SKILL.md 文件加载技能定义，无需修改代码即可让智能体专业化。 | [Agent Skills 文档](https://docs.swarms.world/agents/agent-skills) |


---

## 示例

[点击这里](examples/README.md)浏览全面的示例和教程，学习如何高效使用 Swarms。

---

## 为 Swarms 做贡献

Swarms 是一个开源、社区驱动的框架，旨在通过为部署和编排数百万智能体提供强大的基础设施，加速实现完全自主的世界。通过贡献，你可以推动多智能体 AI 的发展，与志同道合的伙伴协作，塑造智能体经济，并提升自己的专业能力。

在我们的[贡献者指南](https://docs.swarms.world/community/contributing)中了解如何产生有意义的影响。

### 如何贡献

我们让参与贡献变得很简单。你可以这样开始：

1. **找一个要解决的 Issue：** 最好的起点是访问我们的[**贡献项目看板**](https://github.com/users/kyegomez/projects/1)。留意带有 `good first issue` 标签的 issue，它们是专门为新贡献者挑选的。

2. **报告 Bug 或提出功能需求：** 有新想法，或发现了不正常的地方？我们很乐意听取你的意见。请在 GitHub Issues 页面[**提交 Bug 报告或功能需求**](https://github.com/kyegomez/swarms/issues)。

3. **了解我们的工作流和规范：** 在提交你的工作之前，请阅读完整的[**贡献指南**](https://github.com/kyegomez/swarms/blob/master/CONTRIBUTING.md)。为了保持代码质量，我们也建议你阅读[**代码整洁**](https://docs.swarms.world/community/contributing-to-docs)指南。

4. **加入讨论：** 想参与路线图讨论并与其他开发者交流，请加入我们的 [**Discord**](https://discord.gg/EamjgSaEQf) 社区。

5. **所有提交、PR 和 Issue 都必须使用 WARP：** 无论是人还是 AI 智能体，所有贡献者的提交信息、PR 标题和 Issue 标题都必须采用 WARP（Warp Speed Protocol）速记格式：`[TYPE][Function/FileName][Short Description]`，例如 `[FIX][Agent._run][Raise AgentLLMError after retry exhaustion]`。完整规范见 [**WARP Git Message Skill**](https://swarms.world/prompt/32d1e7b4-34da-4035-bc05-d18f8e71a2f1)。未使用 WARP 的 Issue 和 PR 会排在使用了 WARP 的之后处理，因此不使用会有延迟。

### 感谢我们的贡献者

感谢你为 swarms 做出的贡献。你的工作备受重视和认可。

<a href="https://github.com/kyegomez/swarms/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kyegomez/swarms" />
</a>


## 加入 Swarms

我们的使命是构建并扩展集体超级智能（CSI）。我们相信，大规模的多智能体协作将远比 AGI 和 ASI 更加智能。我们正在积极招募多个岗位的优秀人才，以加速实现这一愿景。加入我们的团队，一起构建、维护和扩展 Swarms Python 包、Swarms 市场以及我们不断壮大的产品系列。

- **查看在招职位：** [swarms.ai/hiring](https://swarms.ai/hiring)

- **联系我们：** 发送邮件至 [kye@swarms.world](mailto:kye@swarms.world) 了解更多



## 加入 Discord

加入 **[Swarms Discord](https://discord.gg/EamjgSaEQf)**，与数千名智能体开发者和 AI 工程师一起获取技术支持、展示项目、开展协作，并了解 swarms 生态的最新动态。

[加入 Swarms Discord →](https://discord.gg/EamjgSaEQf)

-----

## 加入 Swarms 社区！

加入我们的智能体工程师和研究者社区，获取技术支持、前沿动态，以及世界级智能体工程洞见的独家访问权限！

| 平台 | 说明 | 链接 |
|----------|-------------|------|
| 文档 | 官方文档与指南 | [docs.swarms.world](https://docs.swarms.world) |
| 博客 | 最新动态与技术文章 | [Medium](https://medium.com/@kyeg) |
| Discord | 实时聊天与社区支持 | [加入 Discord](https://discord.gg/EamjgSaEQf) |
| Twitter | 最新消息与公告 | [@swarms_corp](https://twitter.com/swarms_corp) |
| LinkedIn | 职业网络与动态 | [The Swarm Corporation](https://www.linkedin.com/company/the-swarm-corporation) |
| YouTube | 教程与演示 | [Swarms 频道](https://www.youtube.com/channel/UC9yXyitkbU_WSy7bd_41SqQ) |
| 活动 | 参加我们的社区活动 | [在此报名](https://lu.ma/swarms_calendar) |
| 入门指导 | 由 Swarms 创始人兼首席维护者 Kye Gomez 带你入门 | [预约指导](https://cal.com/swarms/swarms-onboarding-session) |

------

## 引用

如果你在研究中使用了 **swarms**，请参考 [CITATION.cff](./CITATION.cff) 中的元数据引用本项目。

```bibtex
@misc{SWARMS_2022,
  author  = {Kye Gomez and Pliny and Zack Bradshaw and Ilumn and Harshal and the Swarms Community},
  title   = {{Swarms: Production-Grade Multi-Agent Infrastructure Platform}},
  year    = {2022},
  howpublished = {\url{https://github.com/kyegomez/swarms}},
  note    = {Documentation available at \url{https://docs.swarms.world}},
  version = {latest}
```

---

# 许可证

Swarms 基于 Apache License 2.0 许可证发布。[点击这里了解更多](./LICENSE)
