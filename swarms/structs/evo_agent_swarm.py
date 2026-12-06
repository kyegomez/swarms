import re
from dataclasses import dataclass, field
from typing import Any, Optional

from swarms.structs.agent import Agent
from swarms.structs.auto_swarm_builder import Agents
from swarms.structs.auto_swarm_builder import AutoSwarmBuilder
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
            max_tokens=8000,
        ).run(prompt)

    def run(self, task: str) -> Any:
        self.conversation.add("User", task)
        seed = self.seed_agent
        population = [(seed, seed.run(task=task))]
        self.conversation.add(seed.agent_name, str(population[0][1]))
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
            specs = AutoSwarmBuilder._parse_llm_json(reply)
            children = [
                Agent(
                    agent_name=s.agent_name,
                    system_prompt=s.system_prompt,
                    model_name=seed.model_name,
                    max_loops=1,
                )
                for s in Agents.model_validate(specs).agents
            ][: self.mutation_count]
            outputs = run_agents_concurrently(children, task)
            population = [
                (c, o)
                for c, o in zip(children, outputs)
                if not isinstance(o, Exception)
            ]
            if not population:
                raise RuntimeError("No child agent succeeded")
            for child, output in population:
                self.conversation.add(child.agent_name, str(output))
            ranking = self._ask(
                f"Task: {task}\n\nReturn the top {self.population_size} "
                "output indices, best first, only as [i] [j]:\n\n"
                + "\n\n".join(
                    f"[{i}] {p[1]}" for i, p in enumerate(population)
                )
            )
            keep = [int(i) for i in re.findall(r"\[(\d+)\]", ranking)]
            keep = [i for i in keep if i < len(population)] or [0]
            keep = list(dict.fromkeys(keep))[: self.population_size]
            population = [population[i] for i in keep]
        final = self._ask(
            f"Task: {task}\n\nSynthesize these outputs into one answer:"
            + "".join(f"\n\n{o}" for _, o in population)
        )
        self.conversation.add("Synthesizer", final)
        return history_output_formatter(
            self.conversation, type=self.output_type
        )
