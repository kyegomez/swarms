import concurrent.futures
import traceback
from typing import Callable, List, Optional, Union

from loguru import logger

from swarms.structs.agent import Agent
from swarms.telemetry.otel import ContextThreadPoolExecutor
from swarms.utils.formatter import formatter


def batch_agent_execution(
    agents: List[Union[Agent, Callable]],
    tasks: List[str],
    imgs: Optional[List[str]] = None,
    max_workers: Optional[int] = None,
    verbose: bool = False,
):
    """
    Concurrently execute agents (or callables) on tasks (with optional images).

    Args:
        agents (List[Agent|Callable]): Agents/callables to run.
        tasks (List[str]): Tasks (one per agent).
        imgs (List[str], optional): Images, one per agent. An agent
            is sent an image only when it has one.
        max_workers (int, optional): Thread pool size; None for one thread per agent.
        verbose (bool): When True, print the run panel and log a batch failure. Defaults to False.

    Returns:
        List[Any]: Results (aligned to agents, the exception if that agent raised).
    """
    if len(agents) != len(tasks):
        raise ValueError(
            "Number of agents must match number of tasks"
        )

    if imgs is not None and len(imgs) != len(agents):
        raise ValueError("Number of imgs must match number of agents")

    try:
        logger.info(
            f"Executing {len(agents)} agents on {len(tasks)} tasks"
        )

        # An agent whose run takes only a task fails if sent None.
        img_args = [
            () if img is None else (img,)
            for img in imgs or [None] * len(agents)
        ]

        names = [
            getattr(agent, "agent_name", repr(agent))
            for agent in agents
        ]

        results = [None] * len(agents)

        if max_workers is None:
            max_workers = max(1, len(agents))

        if verbose:
            formatter.print_panel(
                f"Executing {len(agents)} agents on {len(tasks)} tasks using {max_workers} workers"
            )

        with ContextThreadPoolExecutor(
            max_workers=max_workers
        ) as executor:
            future_to_index = {
                executor.submit(
                    getattr(agent, "run", agent), task, *img_arg
                ): index
                for index, (agent, task, img_arg) in enumerate(
                    zip(agents, tasks, img_args)
                )
            }

            for future in concurrent.futures.as_completed(
                future_to_index
            ):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as e:
                    results[index] = e
                    logger.error(
                        f"Task failed for agent {names[index]}: {e}"
                    )

        return results
    except Exception as e:
        if verbose:
            logger.error(
                f"Batch agent execution failed Error: {str(e)} Traceback: {traceback.format_exc()}"
            )
        raise Exception(
            f"Batch agent execution failed Error: {str(e)}"
        )
