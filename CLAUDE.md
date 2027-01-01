# CLAUDE.md — Swarms Framework Guide

This file teaches you how to build agents and multi-agent systems with the **Swarms** framework. Read it before writing any code in this repo.

## Live documentation

This file can lag the code. For current signatures and pages, query the docs MCP server or the plain-text docs:

Two hosted MCP servers give an assistant live Swarms context instead of training data that may predate a rename:

| Server | URL | Key | What it does |
|---|---|---|---|
| Docs | `https://docs.swarms.world/mcp` | none | Searches and reads the current documentation |
| Marketplace | `https://swarms.world/mcp` | Swarms API key for calls | Searches, reads and publishes agents, prompts and tools on [swarms.world](https://swarms.world) |

The whole documentation is also available as plain text at [docs.swarms.world/llms.txt](https://docs.swarms.world/llms.txt) (an index) and [docs.swarms.world/llms-full.txt](https://docs.swarms.world/llms-full.txt) (every page).

Claude Code:

```bash
claude mcp add --transport http swarms-docs https://docs.swarms.world/mcp
claude mcp add --transport http swarms-marketplace https://swarms.world/mcp \
  --header "Authorization: Bearer $SWARMS_API_KEY"
```

Cursor, in `.cursor/mcp.json`:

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

## Installation & Setup

```bash
pip install swarms
```

Set your LLM API key as an environment variable before running:

```bash
export OPENAI_API_KEY="sk-..."        # OpenAI / GPT models
export ANTHROPIC_API_KEY="sk-ant-..." # Claude models
export GROQ_API_KEY="..."             # Groq
# Any provider supported by LiteLLM works
```

All imports come from the top-level `swarms` package:

```python
from swarms import (
    Agent,
    SequentialWorkflow,
    ConcurrentWorkflow,
    AgentRearrange,
    GraphWorkflow,
    SwarmRouter,
    MixtureOfAgents,
    HierarchicalSwarm,
    GroupChat,
    MajorityVoting,
    # ...
)
```

---

## Project Layout

```
swarms/
├── swarms/
│   ├── structs/         # All agent + multi-agent structures (61 files)
│   │   ├── agent.py             # Core Agent class
│   │   ├── conversation.py      # Conversation / memory management
│   │   ├── sequential_workflow.py
│   │   ├── concurrent_workflow.py
│   │   ├── agent_rearrange.py
│   │   ├── graph_workflow.py
│   │   ├── swarm_router.py      # Single-entry-point router
│   │   ├── mixture_of_agents.py
│   │   ├── hierarchical_swarm.py
│   │   ├── groupchat.py
│   │   ├── majority_voting.py
│   │   ├── council_as_judge.py
│   │   ├── debate_with_judge.py
│   │   ├── heavy_swarm.py
│   │   ├── round_robin.py
│   │   ├── planner_worker_swarm.py
│   │   ├── auto_swarm_builder.py
│   │   └── multi_agent_exec.py  # run_agents_concurrently + friends
│   ├── tools/           # Tool utilities, MCP, schema conversion
│   └── utils/           # Logging, formatting helpers
├── examples/            # 586 runnable examples
│   ├── single_agent/
│   ├── multi_agent/
│   ├── tools/
│   └── guides/
└── v12_examples/        # New v12 feature examples
```

Look in `examples/` first before writing new code — there is almost certainly an existing example close to what you need.

---

## Core Primitive: Agent

`Agent` is the single building block everything else composes. All multi-agent structures wrap one or more `Agent` instances.

### Minimal agent

```python
from swarms import Agent

agent = Agent(
    agent_name="Analyst",
    model_name="gpt-5.4",
    max_loops=1,
)

result = agent.run("Summarise the current state of LLM research.")
print(result)
```

### Key constructor parameters

| Parameter | Type | Default | Purpose |
|---|---|---|---|
| `agent_name` | str | `"swarm-worker-01"` | Unique name — used for memory file paths |
| `agent_description` | str | generic | Shown to orchestrators for routing |
| `system_prompt` | str | built-in | The agent's persona / instructions |
| `model_name` | str | `"gpt-6.2-sol"` | Any LiteLLM model string |
| `max_loops` | int \| `"auto"` | `1` | Loops before returning; `"auto"` = autonomous until done |
| `tools` | list[Callable] | `None` | Python functions the agent can call |
| `streaming_on` | bool | `False` | Stream tokens to stdout |
| `interactive` | bool | `False` | REPL mode — prompt user for input each loop |
| `context_length` | int | `128000` | Token budget; triggers compression at 90 %. `None` looks up the model's input window |
| `context_compression` | bool \| None | `None` | Auto-summarise when near context limit (v12). `None` turns it on only for `max_loops="auto"` |
| `persistent_memory` | bool | `False` | Read/write MEMORY.md across restarts (v12); opt in explicitly |
| `temperature` | float or None | `None` | Sampling temperature; omitted from requests when unset |
| `max_tokens` | int | `16384` | Max tokens per LLM call. `None` looks up the model's own output limit |
| `reasoning_effort` | str | `None` | `"low"`, `"medium"`, `"high"` for reasoning models |
| `thinking_tokens` | int | `1024` | Extended thinking budget (Claude) |
| `output_type` | str | `"str-all-except-first"` | How to format returned output |
| `mcp_url` | str | `None` | MCP server URL to load tools from |
| `handoffs` | list | `None` | Agents this agent can hand off to |
| `autosave` | bool | `False` | Save agent state to disk after each run |

### Autonomous loop (`max_loops="auto"`)

With `max_loops="auto"` the agent repeats model call → tool calls → tool results. The run ends when the model replies without calling a tool, or after `max_subtask_iterations` turns. It has 19 built-in tools:

| Group | Tools |
|---|---|
| Files | `read`, `write`, `edit`, `patch`, `list`, `glob`, `grep` |
| Shell and code | `bash`, `lsp` |
| Web | `webfetch`, `websearch` |
| Task tracking | `todowrite`, `todoread` |
| Interaction | `question`, `skill` |
| Delegation | `create_sub_agent`, `assign_task`, `check_sub_agent_status`, `cancel_sub_agent_tasks` |

These parameters apply only to this mode:

| Parameter | Type | Default | Purpose |
|---|---|---|---|
| `selected_tools` | str \| list[str] | `None` | Built-in tools to enable. `None` is every tool except `bash`, `"all"` adds `bash`, and a list enables only the names in it. Your own `tools` are not filtered |
| `max_subtask_iterations` | int | `100` | Most turns in one run |
| `working_dir` | str | `None` | Base folder for relative paths and `bash`. A new transcript starts with its git branch and `AGENTS.md` / `CLAUDE.md`, when it has them. When unset, files go to the agent's workspace folder and `bash` runs in the process's folder |
| `permission_handler` | Callable | `None` | Called with a built-in tool's name and arguments. `"allow"` runs it; anything else blocks it |
| `hooks` | dict | `None` | Run around built-in tools only. `pre_tool_use(name, args)` can return new arguments; `post_tool_use(name, args, result)` can return text to add to the result |
| `event_callback` | Callable | `None` | Receives `turn_start`, `tool_start`, `tool_end`, `todo_update`, `compaction` and `final` events. The tool events cover built-in tools only |
| `session_path` | str | `None` | JSONL file the transcript is saved to and resumed from |

`examples/single_agent/capabilities/autonomy/autonomous_agents/direct_mode_example.py` shows the last five in use.

```python
agent = Agent(
    agent_name="Researcher",
    model_name="gpt-5.4",
    max_loops="auto",
    interactive=False,
)
result = agent.run("Research the top 5 vector databases and compare them.")
```

### Model names

Use any LiteLLM-compatible string:

```python
# OpenAI
model_name="gpt-5.4"
model_name="gpt-5.4-mini"
model_name="o3"

# Anthropic
model_name="claude-opus-4-7-20251001"
model_name="claude-sonnet-4-6"
model_name="claude-haiku-4-5-20251001"

# Groq
model_name="groq/llama-3.3-70b-versatile"

# Google
model_name="gemini/gemini-2.5-pro"
```

### Running with images

```python
result = agent.run(
    task="Describe what you see in this chart.",
    img="path/to/chart.png",   # or base64 string or URL
)
```

---

## Memory & Persistence (v12)

### `persistent_memory=True` (opt in)

On startup the agent reads `{workspace}/agents/{agent_name}/MEMORY.md` and injects it as a system preamble. On each response it appends to that file. State survives process restarts automatically.

```python
agent = Agent(
    agent_name="ProjectAssistant",
    model_name="gpt-5.4",
    persistent_memory=True,   # off by default; opt in
)
# First run: agent has no prior context
agent.run("My project is called Helios. Remember that.")

# New process, same agent_name → agent remembers "Helios".
# persistent_memory must be set here too; it is False by default.
agent2 = Agent(
    agent_name="ProjectAssistant",
    model_name="gpt-5.4",
    persistent_memory=True,
)
agent2.run("What is my project called?")
```

### `persistent_memory=False` (default)

Fully stateless — no disk reads or writes. Use for short, isolated tasks where carry-over would be harmful.

```python
agent = Agent(
    agent_name="OneShot",
    model_name="gpt-5.4",
    persistent_memory=False,
)
```

### `context_compression` (on by default only for `max_loops="auto"`)

`ContextCompressor` fires automatically when token usage crosses 90 % of `context_length`. It summarises and rewrites `MEMORY.md` in place so long sessions never hit the context wall. The default, `None`, turns it on when `max_loops="auto"` and leaves it off for integer `max_loops`. Pass `True` or `False` to choose either way.

```python
agent = Agent(
    agent_name="LongSession",
    model_name="gpt-5.4",
    max_loops=10,
    context_length=32000,
    context_compression=True,   # integer max_loops needs it turned on
)
```

### Conversation.compact()

Manually collapse history to a single summary. When `memory_md_path` is set and MEMORY.md holds interactions, it archives them with a timestamp before resetting the file:

```python
from swarms.structs.conversation import Conversation

conv = Conversation(system_prompt="You are helpful.")
conv.add("user", "Tell me about X")
conv.add("assistant", "X is ...")

# Collapse history to one summary
conv.compact(summary="User asked about X. Assistant explained X.")
```

---

## Tools

### Python functions as tools

Decorate any Python function with a docstring — the framework converts it to an OpenAI function-calling schema automatically:

```python
import yfinance as yf
from swarms import Agent

def get_stock_price(ticker: str) -> str:
    """Fetch the current stock price for a given ticker symbol.

    Args:
        ticker: Stock ticker symbol, e.g. 'AAPL'.

    Returns:
        Current price as a formatted string.
    """
    data = yf.Ticker(ticker)
    price = data.fast_info["last_price"]
    return f"{ticker}: ${price:.2f}"

agent = Agent(
    agent_name="StockAnalyst",
    model_name="gpt-5.4",
    tools=[get_stock_price],
    max_loops=3,
)
result = agent.run("What is the current price of Apple and Microsoft?")
```

### Multiple tools

```python
agent = Agent(
    agent_name="ResearchAgent",
    model_name="gpt-5.4",
    tools=[search_web, get_stock_price, read_file, write_file],
    max_loops="auto",
)
```

### Tool schema from Pydantic

```python
from swarms.tools.pydantic_to_json import base_model_to_openai_function
from pydantic import BaseModel

class WeatherQuery(BaseModel):
    city: str
    units: str = "celsius"

schema = base_model_to_openai_function(WeatherQuery)
```

---

## Streaming

### Stream to stdout

```python
agent = Agent(
    agent_name="Writer",
    model_name="gpt-5.4",
    streaming_on=True,
)
agent.run("Write a short poem about distributed systems.")
```

### Stream tokens to a callback

```python
def handle_token(token: str) -> None:
    print(token, end="", flush=True)

agent = Agent(
    agent_name="Writer",
    model_name="gpt-5.4",
    streaming_callback=handle_token,
)
agent.run("Write a haiku.")
```

### Async streaming (`arun_stream`)

```python
import asyncio
from swarms import Agent

agent = Agent(agent_name="AsyncWriter", model_name="gpt-5.4", streaming_on=True)

async def main():
    async for token in agent.arun_stream("Explain async/await in Python."):
        print(token, end="", flush=True)

asyncio.run(main())
```

---

## Multi-Agent Structures

### Sequential Workflow

Agents execute **one after another**. The output of each agent is passed as context to the next.

```python
from swarms import Agent, SequentialWorkflow

researcher = Agent(agent_name="Researcher", model_name="gpt-5.4", max_loops=1)
analyst   = Agent(agent_name="Analyst",    model_name="gpt-5.4", max_loops=1)
writer    = Agent(agent_name="Writer",     model_name="gpt-5.4", max_loops=1)

pipeline = SequentialWorkflow(
    agents=[researcher, analyst, writer],
    max_loops=1,
)
result = pipeline.run("Analyse the impact of interest rate hikes on tech stocks.")
```

**When to use:** Linear pipelines where each step depends on the prior step's output. Research → Analysis → Report. Extraction → Transformation → Load.

---

### Concurrent Workflow

All agents run **in parallel** on the same task. Results are collected and returned together.

```python
from swarms import Agent, ConcurrentWorkflow

agents = [
    Agent(agent_name=f"Worker-{i}", model_name="gpt-5.4", max_loops=1)
    for i in range(5)
]

workflow = ConcurrentWorkflow(agents=agents)
results = workflow.run("List 10 use cases for multi-agent AI systems.")
```

**When to use:** Independent subtasks that can run simultaneously. Analysing multiple documents. Querying multiple data sources. Generating multiple creative variants.

---

### AgentRearrange — Flow DSL

Define execution flow as a string using a simple DSL. Mix sequential (`->`) and parallel (`,`) execution.

```python
from swarms import Agent, AgentRearrange

planner  = Agent(agent_name="Planner",  model_name="gpt-5.4", max_loops=1)
coder    = Agent(agent_name="Coder",    model_name="gpt-5.4", max_loops=1)
reviewer = Agent(agent_name="Reviewer", model_name="gpt-5.4", max_loops=1)
tester   = Agent(agent_name="Tester",   model_name="gpt-5.4", max_loops=1)

pipeline = AgentRearrange(
    agents=[planner, coder, reviewer, tester],
    flow="Planner -> Coder -> Reviewer, Tester",
    #        sequential  ↑      parallel  ↑
    max_loops=1,
)
result = pipeline.run("Build a Python function that validates email addresses.")
```

**Flow DSL rules:**
- `A -> B` — A runs, then B receives A's output
- `A, B` — A and B run concurrently with the same input
- `A -> B, C -> D` — A runs first, then B and C run concurrently, then D receives their combined output

`AgentRearrange` has no built-in human-in-the-loop step — every name in `flow` must correspond to an agent in `agents`, or the flow will fail at run time. For a human checkpoint, break the pipeline into separate `AgentRearrange`/`Agent.run()` calls and insert your own logic (e.g. `input()`) between them — see the "Human-in-the-loop with AgentRearrange" pattern below.

**When to use:** Any workflow where you need explicit, readable control over agent execution order and parallelism.

---

### GraphWorkflow — DAG Execution

Full directed-acyclic-graph (DAG) execution. Nodes are agents; edges are dependencies. Topological sort ensures correct order. Supports per-node callbacks and token streaming.

```python
from swarms import Agent, GraphWorkflow

# Build agents
analyst  = Agent(agent_name="Analyst",  model_name="gpt-5.4-mini", max_loops=1)
writer   = Agent(agent_name="Writer",   model_name="gpt-5.4-mini", max_loops=1)
reviewer = Agent(agent_name="Reviewer", model_name="gpt-5.4-mini", max_loops=1)
publisher = Agent(agent_name="Publisher", model_name="gpt-5.4-mini", max_loops=1)

# Build graph
wf = GraphWorkflow()
# Each node's id is its agent's agent_name
for agent in [analyst, writer, reviewer, publisher]:
    wf.add_node(agent)

wf.add_edge(analyst, writer)
wf.add_edge(writer, reviewer)
wf.add_edge(reviewer, publisher)

wf.set_entry_points(["Analyst"])
wf.set_end_points(["Publisher"])

# Run with callbacks
def on_done(node_name: str, result: str) -> None:
    print(f"[{node_name}] finished — {len(result)} chars")

results = wf.run(
    task="Produce a market report on AI chips.",
    on_node_complete=on_done,          # fires after each node
    streaming_callback=lambda node_id, tok: print(tok, end="", flush=True),
)
```

For a diamond (fan-out, then fan-in), see "Pattern: GraphWorkflow with fan-out / fan-in" below.

**When to use:** Complex dependency graphs, fan-out/fan-in patterns, when you need precise control over which agents depend on which.

---

### SwarmRouter — Single Entry Point

`SwarmRouter` is the highest-level abstraction. Pass it a list of agents and a `swarm_type` — it handles the rest. Use this when you want to switch architectures without rewriting orchestration code.

```python
from swarms import Agent, SwarmRouter

agents = [
    Agent(agent_name="Analyst",  model_name="gpt-5.4", max_loops=1),
    Agent(agent_name="Writer",   model_name="gpt-5.4", max_loops=1),
    Agent(agent_name="Reviewer", model_name="gpt-5.4", max_loops=1),
]

router = SwarmRouter(
    agents=agents,
    swarm_type="SequentialWorkflow",   # swap to any SwarmType below
    max_loops=1,
)
result = router.run("Write a blog post about transformer architectures.")
```

**All `swarm_type` options:**

| SwarmType | Behaviour |
|---|---|
| `"SequentialWorkflow"` | Agents run one after another |
| `"ConcurrentWorkflow"` | Agents run in parallel |
| `"AgentRearrange"` | Flow-DSL based execution |
| `"MixtureOfAgents"` | Workers + aggregator layer |
| `"HierarchicalSwarm"` | Boss delegates to workers |
| `"GroupChat"` | Multi-agent round-table discussion |
| `"MultiAgentRouter"` | Task routed to best-fit agent |
| `"MajorityVoting"` | Agents vote; majority wins |
| `"CouncilAsAJudge"` | Council deliberates; judge decides. Builds its own agents |
| `"DebateWithJudge"` | Agents debate; judge rules |
| `"HeavySwarm"` | Intensive multi-loop deep analysis. Builds its own agents |
| `"RoundRobin"` | Round-robin task distribution |
| `"PlannerWorkerSwarm"` | Planner + worker delegation |
| `"LLMCouncil"` | LLM-based council decisions |

`CouncilAsAJudge` and `HeavySwarm` build their own agents from model names, so the `agents` list you give the router is never run and the router warns when you pass one. Choose their models with `council_judge_model_name`, `heavy_swarm_question_agent_model_name` and `heavy_swarm_worker_model_name` instead.

---

### MixtureOfAgents

Multiple **worker** agents each respond to the task independently, then an **aggregator** agent synthesises all responses into a final answer. Repeat for multiple layers.

```python
from swarms import Agent, MixtureOfAgents

workers = [
    Agent(agent_name="Worker-GPT",    model_name="gpt-5.4",       max_loops=1),
    Agent(agent_name="Worker-Claude", model_name="claude-sonnet-4-6", max_loops=1),
    Agent(agent_name="Worker-Llama",  model_name="groq/llama-3.3-70b-versatile", max_loops=1),
]

aggregator = Agent(
    agent_name="Aggregator",
    model_name="gpt-5.4",
    system_prompt="Synthesise the following expert responses into one coherent answer.",
    max_loops=1,
)

moa = MixtureOfAgents(
    agents=workers,
    aggregator_agent=aggregator,
    layers=2,        # run worker→aggregate cycle this many times
    max_loops=1,
)
result = moa.run("What are the best practices for securing a Kubernetes cluster?")
```

**When to use:** High-stakes tasks where you want multiple independent perspectives merged into a consensus. Works especially well with diverse model providers.

---

### HierarchicalSwarm

A director agent breaks the task into subtasks and delegates them to worker agents. Workers report back; director synthesises. The swarm builds its own director from `director_model_name`, with the structured-output schema it needs to give orders.

```python
from swarms import Agent, HierarchicalSwarm

workers = [
    Agent(agent_name="DataWorker",    model_name="gpt-5.4-mini", max_loops=1),
    Agent(agent_name="WritingWorker", model_name="gpt-5.4-mini", max_loops=1),
    Agent(agent_name="ReviewWorker",  model_name="gpt-5.4-mini", max_loops=1),
]

swarm = HierarchicalSwarm(
    director_model_name="gpt-5.4",
    agents=workers,
    max_loops=2,
)
result = swarm.run("Produce a comprehensive competitive analysis of the AI chip market.")
```

**When to use:** Tasks naturally decomposed into subtasks where a coordinator must manage work allocation and synthesis.

---

### GroupChat

A turn-based groupchat with one speaker per turn. Each turn, all agents privately bid via a `respond(score, message)` tool call with a self-rated desire to speak (0..1) and the reply they would give. The single highest bidder whose score clears `threshold` (after subtracting `recency_penalty` for agents that spoke within `recency_window` turns) takes the floor and has its message posted. The chat ends when no agent bids above `threshold` for a turn (a conversational lull), or when `max_loops` total messages have been posted.

```python
from swarms import Agent
from swarms.structs.groupchat import GroupChat, RESPOND_TOOL

# Every agent MUST carry RESPOND_TOOL so the chat can ask it whether to speak.
# Recommended per-agent: max_loops=1, persistent_memory=False.
optimist = Agent(
    agent_name="Optimist",
    system_prompt="You argue for the benefits.",
    model_name="gpt-5.4",
    max_loops=1,
    persistent_memory=False,
    tools_list_dictionary=[RESPOND_TOOL],
)
pessimist = Agent(
    agent_name="Pessimist",
    system_prompt="You argue for the risks.",
    model_name="gpt-5.4",
    max_loops=1,
    persistent_memory=False,
    tools_list_dictionary=[RESPOND_TOOL],
)
realist = Agent(
    agent_name="Realist",
    system_prompt="You seek balanced analysis.",
    model_name="gpt-5.4",
    max_loops=1,
    persistent_memory=False,
    tools_list_dictionary=[RESPOND_TOOL],
)

chat = GroupChat(
    agents=[optimist, pessimist, realist],
    max_loops=10,         # hard cap on total messages posted
    threshold=0.5,        # min decision score (0..1) to publish a reply
    recency_penalty=0.3,  # penalty applied to recent speakers
    recency_window=1,     # number of recent speakers penalized
)
result = chat.run("Should we adopt AI for medical diagnosis?")
```

**Tuning:** raise `threshold` for a more selective room; lower it for livelier chats. Adjust `recency_penalty` and `recency_window` to prevent a single agent from dominating consecutive turns and pass the floor around.

**Calling an agent:** each agent also gets a `call_agent(agent_name, score, message)` tool. A speaker that uses it addresses one participant by name, and that participant answers next without bidding. Pass `agent_calls=False` to turn it off.

---

### MajorityVoting

All agents independently answer the task. The answer that appears in the majority of responses wins.

```python
from swarms import Agent, MajorityVoting

voters = [
    Agent(agent_name=f"Voter-{i}", model_name="gpt-5.4-mini", max_loops=1)
    for i in range(5)
]

mv = MajorityVoting(agents=voters, max_loops=1)
result = mv.run("Is Python or Rust better for building a high-performance web server?")
```

**When to use:** Classification, yes/no decisions, or any task with a discrete answer set where you want noise reduction through consensus.

---

### CouncilAsAJudge

Judges built inside the class score a response on six dimensions (accuracy, helpfulness, harmlessness, coherence, conciseness, instruction adherence), then an aggregator writes the final report. It takes model names, not agents.

```python
from swarms import CouncilAsAJudge

council = CouncilAsAJudge(
    model_name="gpt-5.4",              # the dimension judges
    aggregation_model_name="gpt-5.4",  # the aggregator
)
result = council.run(
    "Task: Should we store user biometric data on-device only?\n"
    "Response: Yes. On-device storage keeps the raw data off our servers."
)
```

---

### DebateWithJudge

A pro agent and a con agent argue opposing positions for multiple rounds. A judge delivers a verdict at the end.

```python
from swarms import Agent, DebateWithJudge

pro  = Agent(agent_name="Pro",  system_prompt="Argue strongly in favour.",  model_name="gpt-5.4", max_loops=1)
con  = Agent(agent_name="Con",  system_prompt="Argue strongly against.",    model_name="gpt-5.4", max_loops=1)

judge = Agent(
    agent_name="Judge",
    system_prompt="Evaluate the debate and deliver an objective verdict.",
    model_name="gpt-5.4",
    max_loops=1,
)

debate = DebateWithJudge(
    pro_agent=pro,
    con_agent=con,
    judge_agent=judge,
    max_loops=3,   # 3 rounds of argument
)
result = debate.run("Motion: Open-source LLMs will surpass closed-source models by 2027.")
```

---

### HeavySwarm

A question agent writes a question for each of four worker agents (research, analysis, alternatives, verification), and a synthesis agent combines their answers into one report. Best for research-grade analysis.

```python
from swarms import HeavySwarm

swarm = HeavySwarm(
    question_agent_model_name="gpt-5.4",
    worker_model_name="gpt-5.4",
)
result = swarm.run("Derive a novel approach to solving the alignment problem in AI.")
```

Or via `SwarmRouter`. HeavySwarm builds its own agents, so give the router the model names rather than an `agents` list:

```python
from swarms import SwarmRouter

router = SwarmRouter(
    swarm_type="HeavySwarm",
    heavy_swarm_question_agent_model_name="gpt-5.4",
    heavy_swarm_worker_model_name="gpt-5.4",
)
result = router.run("Deep analysis: implications of AGI on global labour markets.")
```

---

### RoundRobinSwarm

Every agent takes a turn on the task, in a fixed order, and each agent sees the turns before it. `max_loops` sets how many times the whole roster goes around, so one `run` makes `len(agents) * max_loops` agent calls.

```python
from swarms import Agent, RoundRobinSwarm

agents = [
    Agent(agent_name=f"Handler-{i}", model_name="gpt-5.4-mini", max_loops=1)
    for i in range(3)
]

rr = RoundRobinSwarm(agents=agents, max_loops=1)

result = rr.run("Draft, critique and refine a launch announcement.")
```

---

### PlannerWorkerSwarm

A planner–worker–judge loop: the swarm builds its own planner and judge from
`planner_model_name` / `judge_model_name`, while `agents` are the workers that
claim and execute plan steps.

```python
from swarms import Agent, PlannerWorkerSwarm

workers = [
    Agent(agent_name=f"Worker-{i}", model_name="gpt-5.4-mini", max_loops=2)
    for i in range(4)
]

swarm = PlannerWorkerSwarm(
    agents=workers,
    planner_model_name="gpt-5.4",
    judge_model_name="gpt-5.4",
    max_loops=1,
)
result = swarm.run("Build a complete go-to-market strategy for a B2B SaaS product.")
```

---

### AutoSwarmBuilder

Pass a high-level description of the task. With `auto_execute=True` (or `run(task, execute=True)`), the builder creates the agents, assigns roles, picks a swarm architecture and runs it.

```python
from swarms import AutoSwarmBuilder

builder = AutoSwarmBuilder(
    name="MarketResearchSwarm",
    description="A swarm that produces comprehensive market research reports",
    max_loops=2,
    auto_execute=True,
)
result = builder.run("Research the electric vehicle market and identify growth opportunities.")
```

Without either flag, `run` only designs the swarm and returns a spec, chosen by `swarm_type`: `"return-agents"` (the default, agent specifications), `"return-swarm-router-config"` (the full router config) or `"return-agents-objects"` (built `Agent` objects that have not run).

**When to use:** Rapid prototyping, when you don't know yet which structure fits, or when you want the LLM to decide.

---

## Utility Execution Helpers

```python
from swarms.structs.multi_agent_exec import (
    run_agents_concurrently,
    run_agents_concurrently_async,
    run_agents_with_different_tasks,
    run_single_agent,
)

# Same task, all agents in parallel
results = run_agents_concurrently(agents=agents, task="Summarise the news today.")

# Different task per agent
pairs = list(zip(agents, tasks))  # (agent, task) tuples
results = run_agents_with_different_tasks(pairs)

# Async version
import asyncio
results = asyncio.run(run_agents_concurrently_async(agents=agents, task="..."))
```

---

## Async Support

```python
import asyncio
from swarms import Agent

agent = Agent(agent_name="AsyncAgent", model_name="gpt-5.4")

async def main():
    # Standard async run
    result = await agent.arun("What is the capital of France?")
    print(result)

    # Streaming async run
    async for token in agent.arun_stream("Explain quantum entanglement."):
        print(token, end="", flush=True)

asyncio.run(main())
```

---

## MCP Tool Integration

Load tools from any MCP server. The agent auto-discovers available tools on startup.

```python
from swarms import Agent

# Single MCP server
agent = Agent(
    agent_name="MCPAgent",
    model_name="gpt-5.4",
    mcp_url="http://localhost:8000/sse",   # SSE endpoint
    max_loops="auto",
)

# Multiple MCP servers
agent = Agent(
    agent_name="MultiMCPAgent",
    model_name="gpt-5.4",
    mcp_urls=[
        "http://localhost:8000/sse",
        "http://localhost:8001/sse",
    ],
    max_loops="auto",
)

result = agent.run("Use the available tools to complete the task.")
```

Use two accounts on one server by giving each connection its own credentials (or its own `env` for a stdio server) and a name:

```python
from swarms.schemas.mcp_schemas import MCPConnection

agent = Agent(
    agent_name="TwoAccountsAgent",
    model_name="gpt-5.4",
    mcp_configs=[
        MCPConnection(name="prod", url="http://localhost:8000/mcp", api_key="env:PROD_KEY"),
        MCPConnection(name="staging", url="http://localhost:8000/mcp", api_key="env:STAGING_KEY"),
    ],
)
```

The first account's tools keep their names and the second's are prefixed: `query` runs on prod and `staging_query` on staging. Different servers that offer the same tool name are told apart the same way.

Accounts that log in through the browser (`MCPOAuthConfig` without `access_token` or `client_credentials`) each need their own `redirect_uri`, for example `http://127.0.0.1:8766/callback` for the second. They also need a different `client_id`, header or `token_storage_path`: a different `name` alone does not make a second account.

`mcp_api_key`, `mcp_authorization_token` and `mcp_oauth` on the agent apply only to servers with no credential of their own: an `api_key`, an `authorization_token`, `oauth`, or a header named `Authorization` or like the connection's `api_key_header`. Any other custom header does not count, because the code cannot tell a tenant header such as `X-Tenant` from a key. If a server takes its key in a custom header, set `api_key` and `api_key_header` on its `MCPConnection`.

Fetch tools manually:

```python
from swarms.tools import MCPManager

manager = MCPManager(mcp_url="http://localhost:8000/sse")
tools = manager.get_tools()  # OpenAI function schemas

import asyncio
tools = asyncio.run(manager.aget_tools())
```

---

## Conversation Management

`Conversation` manages message history with optional disk persistence.

```python
from swarms.structs.conversation import Conversation

conv = Conversation(
    system_prompt="You are a helpful assistant.",
    time_enabled=True,         # include ISO timestamps in history
)

conv.add("user", "What is 2+2?")
conv.add("assistant", "4.")

# Get history as string (includes timestamps in v12)
history_str = conv.return_history_as_string()

# Collapse history to one summary
conv.compact(summary="User asked basic arithmetic. Answer: 4.")
```

---

## Choosing the Right Structure

| Situation | Use |
|---|---|
| Simple single task | `Agent` |
| Linear A→B→C pipeline | `SequentialWorkflow` |
| Same task, many agents at once | `ConcurrentWorkflow` |
| Custom mix of sequential + parallel | `AgentRearrange` |
| Complex dependency graph / DAG | `GraphWorkflow` |
| Need per-node callbacks or streaming | `GraphWorkflow` |
| Multiple models, one synthesised answer | `MixtureOfAgents` |
| Manager delegates to specialists | `HierarchicalSwarm` |
| Open discussion / brainstorming | `GroupChat` |
| Discrete decision via consensus | `MajorityVoting` |
| High-stakes ruling with deliberation | `CouncilAsAJudge` |
| Structured adversarial debate | `DebateWithJudge` |
| Deep research, many loops | `HeavySwarm` |
| Don't know yet / rapid prototyping | `AutoSwarmBuilder` |
| Need to switch architectures easily | `SwarmRouter` |

---

## Common Patterns & Recipes

### Pattern: Research → Write → Review pipeline

```python
from swarms import Agent, SequentialWorkflow

pipeline = SequentialWorkflow(agents=[
    Agent(agent_name="Researcher", system_prompt="You research topics thoroughly.", model_name="gpt-5.4"),
    Agent(agent_name="Writer",     system_prompt="You write clear, engaging content.", model_name="gpt-5.4"),
    Agent(agent_name="Editor",     system_prompt="You improve clarity and fix errors.", model_name="gpt-5.4"),
], max_loops=1)

result = pipeline.run("Write an article about the history of neural networks.")
```

### Pattern: Fan-out to specialists, fan-in to synthesiser

```python
from swarms import Agent, MixtureOfAgents

specialists = [
    Agent(agent_name="TechExpert",    system_prompt="Analyse the technical aspects.", model_name="gpt-5.4"),
    Agent(agent_name="BusinessExpert",system_prompt="Analyse the business aspects.", model_name="gpt-5.4"),
    Agent(agent_name="LegalExpert",   system_prompt="Analyse the legal aspects.",   model_name="gpt-5.4"),
]
synthesiser = Agent(agent_name="Synthesiser", model_name="gpt-5.4",
                    system_prompt="Combine expert analyses into one coherent report.")

moa = MixtureOfAgents(agents=specialists, aggregator_agent=synthesiser)
result = moa.run("Evaluate the risks of launching a fintech product in the EU.")
```

### Pattern: Autonomous agent with tools and memory

```python
import os
from swarms import Agent

def search_web(query: str) -> str:
    """Search the web for a query and return results."""
    # your implementation
    ...

def write_file(filename: str, content: str) -> str:
    """Write content to a file."""
    with open(filename, "w") as f:
        f.write(content)
    return f"Written to {filename}"

agent = Agent(
    agent_name="AutonomousResearcher",
    model_name="gpt-5.4",
    max_loops="auto",
    tools=[search_web, write_file],
    persistent_memory=True,
    context_compression=True,
    context_length=32000,
)
agent.run("Research the top 10 open-source LLMs and write a comparison report to report.md")
```

### Pattern: Multi-model ensemble with streaming

```python
import sys
from swarms import Agent, ConcurrentWorkflow

agents = [
    Agent(agent_name="GPT",    model_name="gpt-5.4",          max_loops=1),
    Agent(agent_name="Claude", model_name="claude-sonnet-4-6", max_loops=1),
    Agent(agent_name="Gemini", model_name="gemini/gemini-2.5-pro", max_loops=1),
]

workflow = ConcurrentWorkflow(agents=agents)
results = workflow.run("What is the most important unsolved problem in mathematics?")

# One message per agent; role is the agent's name
for message in results:
    print(f"\n=== {message['role']} ===\n{message['content']}")
```

### Pattern: Human-in-the-loop with AgentRearrange

`AgentRearrange` has no native human-in-the-loop step — chain separate `.run()` calls yourself and insert your own checkpoint logic between them:

```python
from swarms import Agent

drafter  = Agent(agent_name="Drafter",  model_name="gpt-5.4")
finisher = Agent(agent_name="Finisher", model_name="gpt-5.4")

draft = drafter.run("Draft a press release about our product launch.")

print(f"\nAgent says:\n{draft}\n")
feedback = input("Your feedback: ")

result = finisher.run(f"Revise this draft based on the feedback.\n\nDraft:\n{draft}\n\nFeedback:\n{feedback}")
```

### Pattern: GraphWorkflow with fan-out / fan-in

```python
from swarms import Agent, GraphWorkflow

ingestion = Agent(agent_name="Ingestion", model_name="gpt-5.4-mini", max_loops=1)
branch_a  = Agent(agent_name="BranchA",   model_name="gpt-5.4-mini", max_loops=1)
branch_b  = Agent(agent_name="BranchB",   model_name="gpt-5.4-mini", max_loops=1)
merger    = Agent(agent_name="Merger",    model_name="gpt-5.4",      max_loops=1)

wf = GraphWorkflow()
for a in [ingestion, branch_a, branch_b, merger]:
    wf.add_node(a)

wf.add_edge(ingestion, branch_a)
wf.add_edge(ingestion, branch_b)
wf.add_edge(branch_a, merger)
wf.add_edge(branch_b, merger)

wf.set_entry_points(["Ingestion"])
wf.set_end_points(["Merger"])

results = wf.run(task="Process this dataset from two angles and merge the findings.")
```

---

## Contributing: WARP Git Messages (required)

Every commit message, PR title and issue title you write for this repository must use the WARP (Warp Speed Protocol) shorthand. This is required of AI agents exactly as it is of people; a PR or issue without it is triaged later, so expect a delay if it is skipped.

```
[TYPE][Function/FileName][Short Description]
```

- `TYPE` in capitals: for example `FEAT`, `FIX`, `DOCS`, `REFACTOR`, `TEST`, `CHORE`.
- `Function/FileName`: the function, class, module or file the change is about.
- `Short Description`: one imperative line.

```
[FIX][Agent._run][Raise AgentLLMError after retry exhaustion]
[FEAT][MCPDeployer][Serve several agents as separate tools]
[DOCS][README][Add the MCPDeployer section]
```

Full specification: the [WARP Git Message Skill](https://swarms.world/prompt/32d1e7b4-34da-4035-bc05-d18f8e71a2f1) on the Swarms marketplace. Load it before writing a commit message, PR or issue for this repo.

---

## Contributing: Disclose AI authorship (required)

Every commit, PR and issue that an AI agent wrote, in whole or in part, must say so. The disclosure must be accurate: name the agent and the **exact model version** that actually did the work (for example, `Claude Opus 5.5`, `GPT-5.4`, or `Gemini 2.5 Pro` — not just a family name like `Claude`, `GPT`, or `Gemini`). Never leave it out, and never name a different agent or model. **All PRs must specify the exact model version used, or they will be rejected and closed.**

- **Commits:** end the message with a co-author trailer naming the exact model version.
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  ```
  Other agents use the trailer they add by default, for example `Co-authored-by: Cursor <cursoragent@cursor.com>`.
- **PRs and issues:** end the body with a line naming the agent and the **exact model version**. PRs missing the exact model version will be rejected and closed.
  ```
  🤖 Generated with [Claude Code](https://claude.com/claude-code) (Claude Opus 5.5)
  ```
- **No private links:** never add `Claude-Session:` trailers or `claude.ai/code/session_...` URLs.

These markers are also what labels a PR or issue `ai-generated`, so never strip them.

---

## Contributing: Latest frontier models only (required)

Only PRs made with the latest generation of frontier models are accepted. A PR made with an older generation, or with a smaller or mid-tier model, will be closed without review.

- **Use the provider's newest frontier generation.** For Anthropic that is currently Claude Opus 5.5 or Claude Fable 5.2. For any other provider, use its newest flagship generation, not an earlier one.
- **Older generations are not accepted**, for example Claude Opus 5, Claude Fable 5.1 or any Claude 4 model.
- **Smaller tiers are not accepted**, even from the latest generation: Claude Sonnet and Claude Haiku, and other providers' mini, flash or lite models.
- **Every commit counts.** If any commit in a PR was made by a model that is not accepted, the whole PR is treated as made by it, even when later commits use a latest model.
- **Name the model.** A PR that does not state its exact model version, as the section above requires, is treated as made by an older model and closed.

Closed PRs get a comment saying why. Redo the change with a latest frontier model and open a new PR.

---

## Contributing: No bounties (required)

Issues and PRs that contain the word "bounty" are not accepted. This covers the title and the body, and every form of it: bounty claims, proposals, inquiries and links to a bounty program.

- **They are closed automatically.** `.github/workflows/block-bounty.yml` checks new and edited issues at once, and all open issues and PRs every 15 minutes. It skips maintainers and Dependabot.
- **Coding agents:** never open an issue or PR here to claim, propose or ask about a bounty.
- **A useful report or change is still welcome.** Open a new issue or PR without the mention.

---

## Contributing: Label every PR (required, all contributors)

Every PR must carry labels that say what kind of change it is and which part of the framework it touches. This applies to every contributor: maintainers and fork contributors, people and AI agents alike. An unlabelled PR cannot be filtered or triaged, so add the labels yourself when you open the PR. Do not leave them to a workflow: the labelling workflows do not always run.

A PR needs a label from each of these groups:

| Group | Labels | How to pick it |
|---|---|---|
| Category | `bug`, `enhancement`, `performance`, `tech-debt`, `documentation`, `tests` | One, from the WARP `TYPE` in the title (table below) |
| Area | `structs`, `agents`, `tools`, `utils`, `prompts`, `telemetry`, `memory`, `models`, `artifacts` | One for each `swarms/` subpackage the PR changes, as mapped in `.github/labeler.yml`. A PR that changes nothing under `swarms/` has none |
| Authorship | `ai-generated` | Required when an AI agent wrote any part of the PR |

Pick the category from the WARP `TYPE` in the title:

| WARP `TYPE` | Category label |
|---|---|
| `FIX` | `bug` |
| `FEAT` | `enhancement` |
| `PERF` | `performance` |
| `REFACTOR`, `CHORE` | `tech-debt` |
| `DOCS` | `documentation` |
| `TEST` | `tests` |

Pass every label when you create the PR:

```bash
gh pr create --title '[FIX][Agent._run][Raise AgentLLMError after retry exhaustion]' \
  --label bug --label structs --label ai-generated
```

After the PR is open, check that every group is present and add any label that is missing:

```bash
gh pr view <number> --json labels --jq '.labels[].name'
gh pr edit <number> --add-label structs
```

- **Use existing labels only.** Do not create a new label for one PR; list them with `gh label list`.
- **One category per PR.** A PR that needs two is doing two things and should be split.
- **Never remove a label someone else or a workflow added**, and never remove `ai-generated`.
- **No permission to label:** a fork contributor without triage rights cannot set labels. Put every label on the first line of the PR body instead, for example `Labels: bug, structs, ai-generated`, so a maintainer can apply them. A PR with neither labels nor this line is triaged last.

### Coding agents: labelling is part of opening the PR (required)

If you are a coding agent (Claude Code, Cursor, Codex or any other), a PR you open is not finished until its labels are on it. Agent-written PRs keep arriving with no labels, so do every step below yourself, on every PR you open, without being asked.

1. **Label in the same command that opens the PR.** Pass the category, each area and `ai-generated` to `gh pr create`. Do not open the PR first and plan to label it later.
2. **Read the labels back.** Run `gh pr view <number> --json labels --jq '.labels[].name'` and check that all three groups are there. A successful `gh pr create` is not proof.
3. **Add what is missing through the REST API.** `gh pr edit --add-label` can fail on this repository with a GraphQL "Projects (classic)" error and leave the PR unlabelled, so use:
   ```bash
   gh api -X POST repos/kyegomez/swarms/issues/<number>/labels \
     -f 'labels[]=bug' -f 'labels[]=structs' -f 'labels[]=ai-generated'
   ```
4. **Keep the labels true.** When a later push changes another `swarms/` subpackage, add its area label.
5. **Do not report the PR as opened until step 2 passes.** If you have no permission to label, say so in your report and put the `Labels:` line first in the PR body, as described above.

The same holds for a PR you update on someone's behalf: if it has no labels and you can set them, set them.

---

## Contributing: Update the framework docs (required, non-negotiable)

The docs site lives in a separate repo, [The-Swarm-Corporation/swarms-framework-docs](https://github.com/The-Swarm-Corporation/swarms-framework-docs). **Every PR that affects a public-facing parameter or method, or that could make any page of the docs wrong or incomplete, must come with its own PR to swarms-framework-docs.** This is non-negotiable: a framework PR without its docs PR will not be merged.

It applies to every one of these:

- **New methods and parameters:** every new public method, function or parameter, however small.
- **New features:** a new class, structure, function or module gets its own page, or a section on the page it belongs to.
- **Input parameters:** an added, removed or renamed parameter, or a changed default.
- **Output:** a changed return value, return type or output format.
- **Behaviour:** a change in what a documented method does, raises or sends to the model.
- **Removals and renames:** delete or rename the page, and add a redirect in `docs.json` so old links still work.

Open the docs PR at the same time as the framework PR and link each from the other. If the docs must wait for the framework PR to merge, still open the docs PR now; it is held until the framework PR merges. A docs issue in place of a PR does not count. Only changes users cannot see, such as tests, comments, or a refactor that keeps the same API and behaviour, need no docs PR, and the framework PR should say so.

The docs are a Mintlify site: pages are `.mdx` files and the navigation is in `docs.json`. Run `mint broken-links` and `mint validate` in the docs repo before opening the PR.

---

## Tests: only where they earn their place

Not every change needs a unit test. Add one when it pins behaviour a user relies on that a later change could break: a bug fix, a new feature or a changed default. Renames, formatting, comments and docs need none, and neither does removing unused code (see below).

When you do add a test, keep it small, compact and fast:

- One test per behaviour. Put several cases in one table-driven test, not in near-copies.
- Stub the model and the network. No live API calls, sleeps or real servers unless the behaviour is about them.
- Reuse the stubs and helpers already in the test file instead of writing new ones.
- Assert what a caller sees, not private state the change did not touch.
- It must fail on the unpatched code and run in well under a second.

---

## Code style: Google's Python guide and PEP 8 (required)

All new Python code in a PR must follow [Google's Python style guide](https://google.github.io/styleguide/pyguide.html) and [PEP 8](https://peps.python.org/pep-0008/) together. A PR that does not will be sent back for changes.

- **PEP 8** covers layout and naming: indentation, whitespace, import order, `snake_case` functions, `CapWords` classes and `UPPER_CASE` constants.
- **Google's guide** covers the rest: `Args`, `Returns` and `Raises` docstring sections, type annotations, specific exceptions instead of a bare `except`, and no mutable default arguments.
- **Where they differ**, follow Google's guide.
- **This repo's own rules come first:** 70-character lines with `black`, importing names directly (`from swarms import Agent`), no backticks in docstrings, and no module docstring or license header in library files.
- **New code only.** Do not restyle code your PR does not otherwise change.

---

## Code style: clean, typed and readable

Write code a reviewer can read top to bottom without stopping.

- **Docstrings:** every public class, function and method gets one. Start with a short phrase saying what it does, then `Args` and `Returns`. Leave out long explanations and design history.
- **Types:** annotate every parameter and every return value. Use `Optional[...]` when `None` is allowed, and prefer a specific type to `Any`.
- **Spacing:** don't pack code together. Put a blank line between methods, and between the logical steps inside a function: setup, the main work, the result.
- **Names:** say what a value is (`agent_outputs`, not `res`). Keep functions short enough to do one thing; split one that needs internal sections.
- **Comments:** keep them to a minimum. See the next section.

```python
def collect_answers(
    agents: List[Agent], task: str
) -> Dict[str, str]:
    """Run each agent on the task and collect its answer.

    Args:
        agents: The agents to run.
        task: The task given to every agent.

    Returns:
        Each agent's answer, keyed by agent name.
    """
    answers: Dict[str, str] = {}

    for agent in agents:
        answers[agent.agent_name] = agent.run(task)

    return answers
```

---

## Docstrings: no backticks

Never put a backtick in a docstring, anywhere in the repo: source, tests and examples alike. That covers single backticks around a name, double backticks, and Sphinx roles such as `` :meth:`close` `` or `` :class:`Agent` ``. Write names as plain words.

A docstring is read as plain text in an editor, in `help()` and in tool schemas sent to a model, where backticks are only noise. Backticks are still fine in Markdown files, comments and the docs site.

```python
# Good
def close(self) -> None:
    """Release one open call; the last release closes every session.

    Waits up to the manager's timeout, or 30 seconds when unset.
    """
```

```python
# Bad
def close(self) -> None:
    """Release one :meth:`open`; the last release closes every session.

    Waits up to the manager's ``timeout``, or `30` when unset.
    """
```

---

## Comments: one line, only when needed

A comment is one line. If it needs a paragraph, it belongs in the docstring. Do not write multi-line comment blocks, banner comments, section dividers, or narration of what the code plainly does. Most code needs no comment at all. When a line really is hard to follow, give it one short, plain comment saying why it is there.

```python
# Good
# Sequential on purpose: agents share a rate-limited client.
return [agent.run(task) for agent in agents]
```

```python
# Bad
# ------------------------------------------------------------
# This function takes a list of agents and runs each of them
# against the provided task, collecting the results into a list
# which is then returned to the caller.
# ------------------------------------------------------------
```

Multi-line comment blocks keep arriving in PRs and keep getting removed. Write them short the first time.

---

## Tests: none for removing unused code

When a change only deletes code nothing uses (a method, a parameter, an attribute, a branch or a line), do not add a unit test for it. A test that the old name is gone, that a signature lacks the parameter, or that passing it raises `TypeError` checks that the deletion happened, which the diff already shows, and it guards nothing a user relies on.

- Delete tests that only exercised the removed code.
- Run the existing tests for the module to show nothing else broke.
- If the removal changes behaviour a caller can see, it was not unused: test that behaviour as for any other change.

---

## What to Avoid

**Don't import from submodules directly** — always import from `swarms`:
```python
# Wrong
from swarms.structs.agent import Agent

# Right
from swarms import Agent
```

**Don't set `max_loops="auto"` without a clear stopping condition** — the agent keeps calling tools until it replies without calling one or reaches `max_subtask_iterations` (100 turns by default). Prefer explicit `max_loops=N` for production tasks.

**Don't give all agents the same `agent_name`** — `persistent_memory` and `MEMORY.md` are keyed on `agent_name`. Duplicate names cause agents to share and corrupt each other's memory.

**Don't instantiate heavyweight structures inside tight loops** — create agents and workflows once, reuse them across calls.

**Don't use `streaming_on=True` and `streaming_callback` together on the same agent** — `streaming_on` streams to stdout; `streaming_callback` streams to your function. Pick one.

**Don't set `context_compression=False` on very long autonomous sessions** — without compression the agent will eventually hit the context limit and raise an error. It is on by default for `max_loops="auto"`; a long integer-loop run needs `context_compression=True`.

**For long-running autonomous agents in production**, always set:
```python
agent = Agent(
    ...
    persistent_memory=True,
    context_compression=True,
    context_length=32000,
    autosave=True,
)
```
