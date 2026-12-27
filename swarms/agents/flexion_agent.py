from typing import List, Dict, Any, Tuple
import time
from datetime import datetime

from swarms.agents.llm_manager import DEFAULT_MODEL_NAME
from swarms.structs.agent import Agent
from swarms.structs.conversation import Conversation
from swarms.structs.usage_utils import total_usage
from swarms.prompts.reflexion_prompts import (
    REFLEXION_PROMPT,
    REFLEXION_EVALUATOR_PROMPT,
    REFLEXION_REFLECTOR_PROMPT,
    REFLEXION_ACT_WITH_MEMORIES_TEMPLATE,
    REFLEXION_EVALUATE_TEMPLATE,
    REFLEXION_REFLECT_TEMPLATE,
    REFLEXION_REFINE_TEMPLATE,
)
from swarms.tools.dynamic_tool_loader import _tokenize

from loguru import logger

_COMMON_WORDS = frozenset(
    """
    what which when where why how whose whom if then than so because while
    do does did done doing have has had having was were been being will may
    might must shall not no nor but they them their he him his she her we us
    our me my mine yours there here also just only very more most much many
    such each every both other another about into over under out up down
    before after again between through during without within until
    itself himself herself myself yourself themselves ours hers theirs
    don doesn didn isn aren wasn weren hasn haven hadn won wouldn couldn
    shouldn ve ll re
    """.split()
)


class ReflexionMemory:
    """
    A memory system for the Reflexion agent to store past experiences, reflections, and feedback.

    Attributes:
        short_term_memory (List[Dict]): Recent interactions and their evaluations
        long_term_memory (List[Dict]): Persistent storage of important reflections and patterns
        memory_capacity (int): Maximum number of entries in long-term memory
    """

    def __init__(self, memory_capacity: int = 100):
        """
        Initialize the memory system.

        Args:
            memory_capacity (int): Maximum number of entries in long-term memory
        """
        self.short_term_memory = []
        self.long_term_memory = []
        self.memory_capacity = memory_capacity

    def add_short_term_memory(self, entry: Dict[str, Any]) -> None:
        """
        Add an entry to short-term memory.

        Args:
            entry (Dict[str, Any]): Memory entry containing task, response, evaluation, etc.
        """
        # Add timestamp to track when memories were created
        entry["timestamp"] = datetime.now().isoformat()
        self.short_term_memory.append(entry)

        # Keep only the most recent 10 entries in short-term memory
        if len(self.short_term_memory) > 10:
            self.short_term_memory.pop(0)

    def add_long_term_memory(self, entry: Dict[str, Any]) -> None:
        """
        Add an important entry to long-term memory.

        Args:
            entry (Dict[str, Any]): Memory entry containing task, response, evaluation, etc.
        """
        entry["timestamp"] = datetime.now().isoformat()

        # Check if similar entry exists to avoid duplication
        for existing in self.long_term_memory:
            if (
                self._similarity(existing, entry) > 0.8
            ):  # Hypothetical similarity threshold
                logger.debug(
                    "Similar entry already exists in long-term memory"
                )
                return

        self.long_term_memory.append(entry)

        # If exceeded capacity, remove oldest or least relevant entry
        if len(self.long_term_memory) > self.memory_capacity:
            self.long_term_memory.pop(0)  # Simple FIFO strategy

    def get_relevant_memories(
        self, task: str, limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve memories relevant to the current task.

        Args:
            task (str): The current task
            limit (int): Maximum number of memories to retrieve

        Returns:
            List[Dict[str, Any]]: Relevant memories, best match first. Empty when none have the same task or share a meaningful word with it.
        """
        # Keyword scoring stands in for embedding similarity
        scored_memories = []

        # Score and combine memories from both short and long-term
        all_memories = self.short_term_memory + [
            memory
            for memory in self.long_term_memory
            if not any(
                memory is recent for recent in self.short_term_memory
            )
        ]
        for memory in all_memories:
            relevance = self._calculate_relevance(memory, task)
            if relevance > 0:
                scored_memories.append((memory, relevance))

        # Sort by relevance score (descending)
        scored_memories.sort(key=lambda x: x[1], reverse=True)

        # Return the top 'limit' memories
        return [memory for memory, score in scored_memories[:limit]]

    def _calculate_relevance(
        self, memory: Dict[str, Any], task: str
    ) -> float:
        """
        Calculate relevance of a memory to the current task.

        Args:
            memory (Dict[str, Any]): The memory entry
            task (str): The current task

        Returns:
            float: Relevance score between 0 and 1
        """
        # Simple implementation - count shared words between task and memory task
        memory_task = memory.get("task", "")
        memory_reflection = memory.get("reflection", "")

        if task.strip() and (
            task.strip().lower() == memory_task.strip().lower()
        ):
            return 1.0

        task_words = set(_tokenize(task)) - _COMMON_WORDS
        memory_words = (
            set(_tokenize(f"{memory_task} {memory_reflection}"))
            - _COMMON_WORDS
        )

        if not task_words or not memory_words:
            return 0.0

        intersection = task_words.intersection(memory_words)
        return len(intersection) / min(
            len(task_words), len(memory_words)
        )

    def _similarity(
        self, entry1: Dict[str, Any], entry2: Dict[str, Any]
    ) -> float:
        """
        Calculate similarity between two memory entries.

        Args:
            entry1 (Dict[str, Any]): First memory entry
            entry2 (Dict[str, Any]): Second memory entry

        Returns:
            float: Similarity score between 0 and 1
        """
        # Simple implementation - compare tasks and reflections
        task1 = entry1.get("task", "")
        task2 = entry2.get("task", "")
        reflection1 = entry1.get("reflection", "")
        reflection2 = entry2.get("reflection", "")

        words1 = set((task1 + " " + reflection1).lower().split())
        words2 = set((task2 + " " + reflection2).lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        return len(intersection) / (
            len(words1) + len(words2) - len(intersection)
        )


class ReflexionAgent:
    """
    An advanced agent that implements the Reflexion framework to improve through self-reflection.

    The agent follows a process of:
    1. Acting on tasks
    2. Evaluating its performance
    3. Generating self-reflections
    4. Using these reflections to improve future responses

    Attributes:
        agent_name (str): The name of the agent
        system_prompt (str): The system prompt for the agent
        model_name (str): The model name used for generating responses
        conversation (Conversation): Instance to manage conversation history
        max_loops (int): Maximum number of reflection iterations per task
        memory (ReflexionMemory): Memory system to store experiences and reflections
        actor (Agent): The agent that generates initial responses
        evaluator (Agent): The agent that evaluates responses
        reflector (Agent): The agent that generates self-reflections
    """

    def __init__(
        self,
        agent_name: str = "reflexion-agent",
        system_prompt: str = REFLEXION_PROMPT,
        model_name: str = DEFAULT_MODEL_NAME,
        max_loops: int = 3,
        memory_capacity: int = 100,
    ) -> None:
        """
        Initializes the ReflexionAgent with specified parameters.

        Args:
            agent_name (str): The name of the agent
            system_prompt (str): The system prompt for the agent
            model_name (str): The model name used for generating responses
            max_loops (int): Maximum number of reflection iterations per task
            memory_capacity (int): Maximum capacity of long-term memory
        """
        self.agent_name = agent_name
        self.system_prompt = system_prompt
        self.model_name = model_name
        self.conversation = Conversation(time_enabled=True)
        self.max_loops = max_loops
        self.memory = ReflexionMemory(memory_capacity=memory_capacity)

        # Actor agent - generates initial responses
        self.actor = Agent(
            agent_name=f"{agent_name}-actor",
            agent_description="You generate thorough, accurate, and helpful responses to tasks",
            system_prompt=system_prompt,
            model_name=model_name,
            max_loops=1,
            output_type="final",
        )

        # Evaluator agent - evaluates responses
        self.evaluator = Agent(
            agent_name=f"{agent_name}-evaluator",
            agent_description="You critically evaluate responses against quality criteria",
            system_prompt=REFLEXION_EVALUATOR_PROMPT,
            model_name=model_name,
            max_loops=1,
            output_type="final",
        )

        # Reflector agent - generates self-reflections
        self.reflector = Agent(
            agent_name=f"{agent_name}-reflector",
            agent_description="You generate insightful self-reflections to improve future responses",
            system_prompt=REFLEXION_REFLECTOR_PROMPT,
            model_name=model_name,
            max_loops=1,
            output_type="final",
        )

        logger.info(
            f"Initialized {self.agent_name} with model {self.model_name}"
        )

    @property
    def usage(self) -> dict:
        """Provider token usage summed over the actor, evaluator and reflector."""
        return total_usage(self)

    def act(
        self,
        task: str,
        relevant_memories: List[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate a response to the given task using the actor agent.

        Args:
            task (str): The task to respond to
            relevant_memories (List[Dict[str, Any]]): Relevant past memories to consider

        Returns:
            str: The generated response
        """
        # Construct prompt with relevant memories if available
        prompt = task
        if relevant_memories and len(relevant_memories) > 0:
            memories_text = "\n\n".join(
                [
                    f"PAST REFLECTION: {memory.get('reflection', 'No reflection available')}"
                    for memory in relevant_memories
                ]
            )
            prompt = REFLEXION_ACT_WITH_MEMORIES_TEMPLATE.format(
                task=task, memories_text=memories_text
            )

        logger.debug(f"Actor prompt: {prompt}")

        # Generate response
        start_time = time.time()
        self.actor.reset()
        response = self.actor.run(task=prompt)
        end_time = time.time()

        logger.debug(
            f"Actor generated response in {end_time - start_time:.2f}s"
        )

        return response

    def evaluate(self, task: str, response: str) -> Tuple[str, float]:
        """
        Evaluate the quality of a response to a task.

        Args:
            task (str): The original task
            response (str): The response to evaluate

        Returns:
            Tuple[str, float]: Evaluation feedback and numerical score
        """
        prompt = REFLEXION_EVALUATE_TEMPLATE.format(
            task=task, response=response
        )

        logger.debug(f"Evaluating response for task: {task[:100]}...")

        self.evaluator.reset()
        evaluation = self.evaluator.run(task=prompt)

        # Regex over prose stands in for structured output
        try:
            # Look for a final score in the format "Final Score: X/10" or similar
            import re

            score_matches = re.findall(
                r"(?:final|overall)\s+score:?\s*(\d+(?:\.\d+)?)",
                evaluation.lower(),
            )
            score = float(score_matches[-1]) if score_matches else 5.0
            # Normalize to 0-1 range
            normalized_score = score / 10.0
        except Exception as e:
            logger.error(f"Failed to extract score: {e}")
            normalized_score = 0.5  # Default mid-range score

        logger.debug(
            f"Evaluation complete. Score: {normalized_score:.2f}"
        )

        return evaluation, normalized_score

    def reflect(
        self, task: str, response: str, evaluation: str
    ) -> str:
        """
        Generate a self-reflection based on the task, response, and evaluation.

        Args:
            task (str): The original task
            response (str): The generated response
            evaluation (str): The evaluation feedback

        Returns:
            str: The self-reflection
        """
        prompt = REFLEXION_REFLECT_TEMPLATE.format(
            task=task, response=response, evaluation=evaluation
        )

        logger.debug(
            f"Generating reflection for task: {task[:100]}..."
        )

        self.reflector.reset()
        reflection = self.reflector.run(task=prompt)

        logger.debug(f"Reflection generated: {reflection[:100]}...")

        return reflection

    def refine(
        self,
        task: str,
        original_response: str,
        evaluation: str,
        reflection: str,
    ) -> str:
        """
        Refine the original response based on evaluation and reflection.

        Args:
            task (str): The original task
            original_response (str): The original response
            evaluation (str): The evaluation feedback
            reflection (str): The self-reflection

        Returns:
            str: The refined response
        """
        prompt = REFLEXION_REFINE_TEMPLATE.format(
            task=task,
            original_response=original_response,
            evaluation=evaluation,
            reflection=reflection,
        )

        logger.debug(f"Refining response for task: {task[:100]}...")

        self.actor.reset()
        refined_response = self.actor.run(task=prompt)

        logger.debug(f"Response refined: {refined_response[:100]}...")

        return refined_response

    def step(
        self,
        task: str,
        iteration: int = 0,
        previous_response: str = None,
    ) -> Dict[str, Any]:
        """
        Process a single task through one iteration of the Reflexion process.

        Args:
            task (str): The task to process
            iteration (int): Current iteration number
            previous_response (str): Response from previous iteration

        Returns:
            Dict[str, Any]: Results of this iteration
        """
        relevant_memories = []
        if previous_response is None:
            relevant_memories = self.memory.get_relevant_memories(
                task
            )
            logger.debug(
                f"Retrieved {len(relevant_memories)} relevant memories"
            )

        # Generate response (or use previous response if provided)
        if previous_response is None:
            response = self.act(task, relevant_memories)
        else:
            response = previous_response

        # Evaluate the response
        evaluation, score = self.evaluate(task, response)

        # Generate reflection
        reflection = self.reflect(task, response, evaluation)

        # Store in memory
        memory_entry = {
            "task": task,
            "response": response,
            "evaluation": evaluation,
            "reflection": reflection,
            "score": score,
            "iteration": iteration,
        }

        self.memory.add_short_term_memory(memory_entry)

        # For high-quality reflections or final iterations, add to long-term memory
        if score > 0.8 or iteration == self.max_loops - 1:
            self.memory.add_long_term_memory(memory_entry)

        # Return results of this step
        return {
            "task": task,
            "response": response,
            "evaluation": evaluation,
            "reflection": reflection,
            "score": score,
            "iteration": iteration,
        }

    def run(
        self, tasks: List[str], include_intermediates: bool = False
    ) -> List[Any]:
        """
        Execute the Reflexion process for a list of tasks.

        Args:
            tasks (List[str]): List of tasks to process
            include_intermediates (bool): Whether to include intermediate iterations in results

        Returns:
            List[Any]: Final responses or complete iteration history
        """
        all_results = []

        for task_idx, task in enumerate(tasks):
            logger.info(f"Processing task {task_idx+1}/{len(tasks)}")

            iterations = []
            best_response = None
            best_score = -1

            # Run through multiple iterations of reflection
            for iteration in range(self.max_loops):
                logger.debug(
                    f"Starting iteration {iteration+1}/{self.max_loops}"
                )

                if iteration == 0:
                    step_result = self.step(task, iteration)
                    step_result["response"]
                else:
                    # Refine previous response
                    prev_result = iterations[-1]
                    refined_response = self.refine(
                        task,
                        prev_result["response"],
                        prev_result["evaluation"],
                        prev_result["reflection"],
                    )

                    # Evaluate and reflect on the refined response
                    step_result = self.step(
                        task, iteration, refined_response
                    )

                iterations.append(step_result)

                # Track best response based on evaluation score
                if step_result["score"] > best_score:
                    best_response = step_result["response"]
                    best_score = step_result["score"]

                # If score is very high, we can stop early
                if step_result["score"] > 0.9:
                    logger.debug(
                        f"Score {step_result['score']} exceeds threshold. Stopping early."
                    )
                    break

            # Add to conversation history (simplified)
            self.conversation.add("user", task)
            self.conversation.add("assistant", best_response)

            # Determine what to return
            if include_intermediates:
                all_results.append(iterations)
            else:
                all_results.append(best_response)

        return all_results
