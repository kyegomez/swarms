import json
from dataclasses import dataclass
from typing import Any, List

from swarms.structs.agent import Agent
from swarms.structs.conversation import Conversation
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.output_types import OutputType


@dataclass
class E2RSwarm:
    agents: List[Agent]
    planner_agent: Agent
    reviewer_agent: Agent
    max_depth: int = 3
    max_retries: int = 2
    max_children: int = 4
    output_type: OutputType = "str-all-except-first"

    def _ask(self, agent: Agent, prompt: str) -> dict:
        agent.reset()
        try:
            return dict(json.loads(str(agent.run(task=prompt))))
        except (TypeError, ValueError):
            return {}

    def _solve(self, node: dict, depth: int) -> str:
        roster = {
            a.agent_name: a.agent_description for a in self.agents
        }
        split = depth < self.max_depth
        plan = self._ask(
            self.planner_agent,
            f"Task: {node.get('task')}\nAgents: {roster}\nReply with JSON"
            ' only: {"agent": "<name>"}'
            + split * ' if the task is atomic, else {"subtasks":'
            f' [{{"task": "...", "criteria": "..."}}]}} with at most {self.max_children} subtasks.',
        )
        nodes = (plan.get("subtasks") or [])[: self.max_children]
        if not split or not nodes:
            return self._execute(node, plan.get("agent"))
        return "\n\n".join(self._solve(n, depth + 1) for n in nodes)

    def _execute(self, node: dict, name: Any) -> str:
        by_name = {a.agent_name: a for a in self.agents}
        agent = by_name.get(name, self.agents[0])
        prompt = f"Task: {node.get('task')}\nCriteria: {node.get('criteria', '')}"
        for _ in range(self.max_retries + 1):
            agent.reset()
            output = str(agent.run(task=prompt))
            review = self._ask(
                self.reviewer_agent,
                f"{prompt}\nDeliverable: {output}\nReply with JSON "
                'only: {"approved": true|false, "feedback": "..."}',
            )
            if review.get("approved"):
                break
            prompt += f"\nFeedback: {review.get('feedback')}"
        return output

    def run(self, task: str) -> Any:
        history = Conversation()
        history.add("User", task)
        history.add("E2RSwarm", self._solve({"task": task}, 0))
        return history_output_formatter(history, self.output_type)
