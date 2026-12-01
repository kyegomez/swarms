import re
from dataclasses import dataclass, field
from typing import Any, Optional

from swarms.structs.agent import Agent
from swarms.structs.auto_swarm_builder import Agents
from swarms.structs.conversation import Conversation
from swarms.structs.multi_agent_exec import run_agents_concurrently
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import LiteLLM
from swarms.utils.output_types import OutputType


@dataclass
class EvoAgentSwarm:
    seed_agent: Agent
    population_size: int = 3
    num_generations: int = 2
    mutation_count: int = 4
    evolution_model_name: str = "gpt-5.4"
    output_type: OutputType = "str-all-except-first"
    conversation: Conversation = field(default_factory=Conversation)

    def _ask(self, prompt: str, schema: Optional[type] = None) -> str:
        return LiteLLM(
            model_name=self.evolution_model_name,
            response_format=schema,
        ).run(prompt)

    def run(self, task: str) -> Any:
        self.conversation.add("User", task)
        population = [
            (self.seed_agent, self.seed_agent.run(task=task))
        ]
        self.conversation.add(
            self.seed_agent.agent_name, str(population[0][1])
        )
        for _ in range(self.num_generations):
            pool = "\n\n".join(
                f"{a.agent_name}: {a.system_prompt}\nOutput: {o}"
                for a, o in population
            )
            reply = self._ask(
                f"Task: {task}\n\nParents:\n{pool}\n\nMutate them into "
                f"{self.mutation_count} diverse specialist agents.",
                Agents,
            )
            children = [
                Agent(
                    agent_name=s.agent_name,
                    system_prompt=s.system_prompt,
                    model_name=self.seed_agent.model_name,
                    max_loops=1,
                )
                for s in Agents.model_validate_json(reply).agents
            ][: self.mutation_count]
            outputs = run_agents_concurrently(children, task)
            for child, output in zip(children, outputs):
                self.conversation.add(child.agent_name, str(output))
            ranking = self._ask(
                f"Task: {task}\n\nReply with the indices of the best "
                f"{self.population_size} outputs, best first.\n\n"
                + "\n\n".join(
                    f"[{i}] {o}" for i, o in enumerate(outputs)
                )
            )
            keep = [int(i) for i in re.findall(r"\d+", ranking)]
            keep = [i for i in keep if i < len(children)] or [0]
            keep = list(dict.fromkeys(keep))[: self.population_size]
            population = [(children[i], outputs[i]) for i in keep]
        final = self._ask(
            f"Task: {task}\n\nSynthesize these outputs into one answer:"
            + "".join(f"\n\n{o}" for _, o in population)
        )
        self.conversation.add("Synthesizer", final)
        return history_output_formatter(
            self.conversation, type=self.output_type
        )
