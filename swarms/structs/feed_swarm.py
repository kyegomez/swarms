"""
FeedSwarm: agents share one board and each reads its own scored feed.

Agents work on one task at the same time and post to a public board. A fast
decision model scores every post against each agent, so a post reaches only
the agents it helps: it is dropped, queued in that agent's feed, or
delivered at once when urgent.

Based on the personalized feed experiments by Ishaan Goyal (2026), which
compared this against pull-only boards and broadcast push.

Thread: https://x.com/IshaanGoyal05/status/2130821580427243916
Harness: https://github.com/GoyalIshaan/one_piece
"""

import functools
import inspect
import json
import re
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

from loguru import logger

from swarms.prompts.feed_swarm_prompts import (
    BOARD_RULES,
    BROADCAST_HEADER,
    BROADCAST_RULES,
    CLOSING_PROMPT,
    FEED_RULES,
    IDLE_RULES,
    MORE_UNREAD,
    NUDGE,
    PULL_IDLE_RULES,
    PULL_RULES,
    RELEVANCE_LEVELS,
    SCORE_INSTRUCTIONS,
    TEAMMATES_LINE,
    URGENT_HEADER,
    WAKE_HEADER,
)
from swarms.structs.agent import DEFAULT_AGENT_DESCRIPTION, Agent
from swarms.structs.context_utils import agent_answer
from swarms.structs.conversation import Conversation
from swarms.structs.decision_model import DecisionModel
from swarms.structs.execution_utils import batched_run
from swarms.structs.feed_swarm_utils import (
    FeedItem,
    PersonalFeed,
    Post,
    file_paths,
    is_substantive_edit,
    keyword_score,
    render_post,
    words,
)
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    bind_context,
    capture_init,
    trace_run,
)
from swarms.utils.generate_id import generate_id
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import LiteLLM, empty_usage
from swarms.utils.output_types import OutputType
from swarms.utils.workspace_manager import WorkspaceManager

__all__ = [
    "FeedItem",
    "FeedSwarm",
    "PersonalFeed",
    "Post",
    "keyword_score",
]

FEED_MODES = ("feed", "broadcast", "pull")
MAX_ITEMS_PER_READ = 6
MAX_URGENT_PER_PUSH = 3
MAX_SEARCH_RESULTS = 5
MAX_LISTED_TEAMMATES = 24
SCORER_WORKERS = 4
PROFILE_CHARS = 220

Scorer = Callable[[str, Dict[str, str]], Dict[str, float]]


@dataclass
class _Member:
    """One agent's state for one run.

    Attributes:
        name: The agent's name.
        source: The agent the caller passed in.
        agent: The copy that runs, with the board tools.
        feed: Its unread posts.
        status: working, idle or finished.
        loops: Model calls made so far.
        loops_since_board: Model calls since it last used the board.
        focus: Its latest post, as a sign of what it is working on.
        files: File paths from its latest tool calls.
        final: Its latest plain-text reply.
        replied: Whether its last model call was a plain-text reply.
        nudged_at: The loop count when it was last nudged.
    """

    name: str
    source: Any
    agent: Any = None
    feed: PersonalFeed = field(default_factory=PersonalFeed)
    status: str = "working"
    loops: int = 0
    loops_since_board: int = 0
    focus: str = ""
    files: Deque[str] = field(
        default_factory=lambda: deque(maxlen=10)
    )
    final: Optional[str] = None
    replied: bool = False
    nudged_at: Optional[int] = None

    def profile(self) -> str:
        """Describe the agent for the scorer in one line.

        Returns:
            The agent's name, role, current work and recent files.
        """
        role = getattr(self.source, "agent_description", None)

        if not role or role == DEFAULT_AGENT_DESCRIPTION:
            role = getattr(self.source, "system_prompt", None) or ""

        parts = [
            f"- {self.name}",
            f"role: {' '.join(role.split())[:PROFILE_CHARS]}",
        ]

        if self.focus:
            parts.append(
                "working on: "
                f"{' '.join(self.focus.split())[:PROFILE_CHARS]}"
            )

        if self.files:
            parts.append(f"files: {', '.join(self.files)}")

        return " | ".join(parts)


class _Episode:
    """Shared state for one run: the board, the members and the clock.

    Args:
        task: The task every agent works on.
        img: Image sent with the task.
        timeout: Seconds the run may take, or None for no limit.
    """

    def __init__(
        self,
        task: str,
        img: Optional[str],
        timeout: Optional[float],
    ) -> None:
        self.task = task
        self.img = img
        self.cond = threading.Condition()
        self.members: Dict[str, _Member] = {}
        self.posts: Dict[str, Post] = {}
        self.threads: List[threading.Thread] = []
        self.pool = ContextThreadPoolExecutor(
            max_workers=SCORER_WORKERS
        )
        self.phase = "work"
        self.routing = 0
        self.stats: Counter = Counter()
        self.started = time.monotonic()
        self.deadline = (
            None if timeout is None else self.started + timeout
        )

    def check_deadline(self) -> None:
        """End the run when its time is up."""
        with self.cond:
            if (
                self.phase == "work"
                and self.deadline is not None
                and time.monotonic() > self.deadline
            ):
                self.phase = "done"
                self.cond.notify_all()


def _safe(tool: Callable[..., str]) -> Callable[..., str]:
    """Return a tool's error as text, so one bad call cannot stop its agent.

    Args:
        tool: The tool to wrap.

    Returns:
        The tool, with exceptions turned into a message for the model.
    """

    @functools.wraps(tool)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return tool(*args, **kwargs)
        except Exception as error:
            return f"Error in {tool.__name__}: {error}"

    return wrapper


def decision_scorer(model: DecisionModel) -> Scorer:
    """Build a scorer that asks a decision model about every agent at once.

    Args:
        model: The decision model.

    Returns:
        A scorer that takes a post and the agents' profiles by name and
        returns each agent's score from 0 to 2.
    """

    def score(
        post: str, profiles: Dict[str, str]
    ) -> Dict[str, float]:
        names = list(profiles)
        state = "\n".join(
            ["BOARD POST:", post, "", "AGENTS:", *profiles.values()]
        )
        questions = {
            f"a{index}": {
                "type": "score",
                "instructions": SCORE_INSTRUCTIONS.format(
                    agent_name=name
                ),
                "criteria": RELEVANCE_LEVELS,
            }
            for index, name in enumerate(names)
        }
        answers = model.run(state, questions)["answers"]

        return {
            name: float(answers[f"a{index}"]["score"])
            for index, name in enumerate(names)
        }

    return score


class FeedSwarm:
    """Agents that share one board and each read their own scored feed.

    Every agent works on the task at the same time and posts what it finds
    to a public board. Each post is scored against every other agent's role,
    current work and files. A post that scores low for an agent never
    reaches it, a relevant one waits in that agent's feed until it calls
    check_feed, and an urgent one is delivered before its next model call.
    An @mention or a reply to an agent's own post is always urgent.

    A working agent is told about routine posts with one line, once enough
    have arrived, so its context is not filled with posts it did not ask
    for. An agent that has finished waits at no cost and is woken by an
    urgent post. The run ends when every agent is waiting or finished and
    nothing is left to deliver.

    Set feed_mode to broadcast to deliver every post to every agent, or to
    pull to deliver nothing, for comparison.

    Based on the personalized feed experiments by Ishaan Goyal (2026).

    Example:
        >>> swarm = FeedSwarm(
        ...     agents=[parser_agent, lexer_agent, test_agent],
        ...     max_loops=12,
        ... )
        >>> swarm.run("Write a small expression evaluator in Python.")
        >>> swarm.stats["filter_rate"]
    """

    def __init__(
        self,
        id: Optional[str] = None,
        name: str = "FeedSwarm",
        description: str = "Agents that share one board and each read their own scored feed",
        agents: Optional[List[Agent]] = None,
        scorer_model_name: Optional[str] = "jev-latest",
        scorer: Optional[Scorer] = None,
        feed_mode: str = "feed",
        queue_threshold: float = 0.65,
        urgent_threshold: float = 1.55,
        max_candidates: int = 20,
        seed_posts: int = 20,
        max_loops: int = 20,
        timeout: Optional[float] = 900.0,
        output_type: OutputType = "dict-all-except-first",
        autosave: bool = False,
        verbose: bool = False,
    ) -> None:
        """Set up the swarm.

        Args:
            id: Identifier. Generated when omitted.
            name: Name of the swarm.
            description: What the swarm is for.
            agents: The agents that work on the task. Each needs a unique
                name. They are copied for every run, so a run leaves them
                unchanged.
            scorer_model_name: Decision model that scores posts, such as
                jev-latest. None scores by shared keywords, with no model
                call.
            scorer: Your own scorer, used instead of the decision model.
                It takes the post text and the agents' profiles by name
                and returns each agent's score from 0 to 2.
            feed_mode: feed scores posts into personal feeds, broadcast
                delivers every post to every agent, and pull delivers
                nothing and leaves agents to search the board.
            queue_threshold: Lowest score that enters an agent's feed.
            urgent_threshold: Lowest score delivered at once.
            max_candidates: Most agents the scorer is asked about for one
                post. On a larger team the agents sharing the most
                keywords with the post are asked about, and the post is
                dropped for the rest.
            seed_posts: Recent posts scored for an agent that joins
                during a run.
            max_loops: Most model calls each agent makes in a run. It
                replaces the agents' own max_loops. An agent stopped by
                it, or by the timeout, gets one more call to give its
                result.
            timeout: Seconds a run may take. None for no limit.
            output_type: How run formats the conversation.
            autosave: Save the conversation to the workspace.
            verbose: Log every post and where it was delivered.

        Raises:
            ValueError: If a setting is out of range, the agents are
                missing or share a name, or the decision model has no API
                key.
        """
        self.id = id or generate_id("feed-swarm")
        self.name = name
        self.description = description
        self.agents = agents
        self.scorer_model_name = scorer_model_name
        self.scorer = scorer
        self.feed_mode = feed_mode
        self.queue_threshold = queue_threshold
        self.urgent_threshold = urgent_threshold
        self.max_candidates = max_candidates
        self.seed_posts = seed_posts
        self.max_loops = max_loops
        self.timeout = timeout
        self.output_type = output_type
        self.autosave = autosave
        self.verbose = verbose
        self.stats: Dict[str, Any] = {}
        self.posts: List[Dict[str, Any]] = []
        self.results: Dict[str, str] = {}
        self.conversation = Conversation(time_enabled=True)
        self.workspace = WorkspaceManager(
            self,
            name=self.name or "feed-swarm",
            verbose=verbose,
            enabled=autosave,
        )
        self.swarm_workspace_dir = self.workspace.dir
        self._usage = empty_usage()
        self._episode: Optional[_Episode] = None
        self._decision_model: Optional[DecisionModel] = None

        self.reliability_check()
        self._scorer = self._build_scorer()
        capture_init(self)

    def reliability_check(self) -> None:
        """Check the settings and the agents.

        Raises:
            ValueError: If a setting is out of range, or the agents are
                missing, are not Agent instances, share a name or use
                max_loops="auto".
        """
        if not self.agents:
            raise ValueError("Agents list cannot be None or empty")

        if self.feed_mode not in FEED_MODES:
            raise ValueError(
                f"feed_mode must be one of {FEED_MODES}, got "
                f"{self.feed_mode!r}"
            )

        if not isinstance(self.max_loops, int) or self.max_loops < 1:
            raise ValueError(
                "max_loops must be an integer of at least 1"
            )

        if (
            not 0
            <= self.queue_threshold
            <= self.urgent_threshold
            <= 2
        ):
            raise ValueError(
                "Thresholds must satisfy 0 <= queue_threshold <= "
                "urgent_threshold <= 2"
            )

        if self.max_candidates < 1 or self.seed_posts < 0:
            raise ValueError(
                "max_candidates must be at least 1 and seed_posts "
                "cannot be negative"
            )

        names: List[str] = []

        for agent in self.agents:
            self._check_agent(agent, names)
            names.append(agent.agent_name)

    def _check_agent(self, agent: Any, taken: List[str]) -> None:
        """Reject a non-Agent, an autonomous-loop agent, or a name already in use."""
        if not isinstance(agent, Agent):
            raise ValueError(
                "FeedSwarm copies each agent for a run, so every agent "
                f"must be an Agent instance, got {type(agent).__name__}"
            )

        if getattr(agent, "max_loops", None) == "auto":
            raise ValueError(
                f'Agent {agent.agent_name!r} uses max_loops="auto". '
                "FeedSwarm sets how many model calls each agent makes "
                "through its own max_loops, so give the agent a number."
            )

        if agent.agent_name in taken:
            raise ValueError(
                "Every agent needs a unique name: feeds and posts are "
                f"keyed by agent name, and {agent.agent_name!r} repeats."
            )

    def _build_scorer(self) -> Optional[Scorer]:
        """Pick the scorer: the caller's, the decision model, or keywords only."""
        if self.feed_mode != "feed":
            return None

        if self.scorer is not None:
            return self.scorer

        if not self.scorer_model_name:
            return None

        try:
            self._decision_model = DecisionModel(
                model_name=self.scorer_model_name
            )
        except ValueError as error:
            raise ValueError(
                f"{error} To run without a decision model, pass "
                "scorer_model_name=None to score by shared keywords, or "
                "pass your own scorer."
            ) from error

        return decision_scorer(self._decision_model)

    @trace_run("FeedSwarm.run", input_params=("task", "img"))
    def run(
        self,
        task: str,
        img: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Run every agent on the task at once, coordinating through the board.

        Args:
            task: The task every agent works on.
            img: Image sent to every agent with the task.

        Returns:
            The conversation formatted by output_type: the task, every
            post in the order it was made, then each agent's last reply.
            The replies are also kept by agent name on the results
            attribute, the board on posts and the delivery counts on
            stats.
        """
        self.conversation = Conversation(time_enabled=True)
        self.conversation.add(role="User", content=task)
        episode = _Episode(task, img, self.timeout)
        self._episode = episode
        scorer_tokens = self._scorer_tokens()

        try:
            with episode.cond:
                for agent in self.agents:
                    self._start(episode, agent)

            self._wait(episode)
        finally:
            with episode.cond:
                episode.phase = "done"
                episode.cond.notify_all()

            episode.pool.shutdown(wait=True, cancel_futures=True)
            self._episode = None

        self._record(episode)
        self.stats["scorer_input_tokens"] = (
            self._scorer_tokens() - scorer_tokens
        )
        self.workspace.save_conversation(self.conversation)

        return history_output_formatter(
            conversation=self.conversation, type=self.output_type
        )

    def batch_run(
        self, tasks: List[str], *args: Any, **kwargs: Any
    ) -> List[Any]:
        """Run the swarm on each task, one after another.

        Args:
            tasks: The tasks to run.

        Returns:
            One run result per task.
        """
        return batched_run(self.run, tasks, *args, **kwargs)

    def add_agent(self, agent: Agent) -> None:
        """Add an agent to the swarm.

        During a run the agent starts on the task at once, and the recent
        posts that matter to it are put in its feed so it catches up.

        Args:
            agent: The agent to add.

        Raises:
            ValueError: If it is not an Agent, or its name is taken.
        """
        self._check_agent(
            agent, [member.agent_name for member in self.agents]
        )
        self.agents.append(agent)
        episode = self._episode

        if episode is None:
            return

        with episode.cond:
            if episode.phase != "work":
                return

            recent = list(episode.posts.values())[-self.seed_posts :]
            member = self._start(episode, agent)

            if self.feed_mode == "feed" and self.seed_posts:
                for post in recent:
                    episode.stats["seeded"] += 1
                    self._score_later(
                        episode, post, [member.name], False, "seed"
                    )

    @property
    def usage(self) -> dict:
        """Provider token usage summed over every run.

        Returns:
            Input, output, cached, reasoning and total tokens for the
            agents. The decision model's tokens are priced differently
            and are reported in stats as scorer_input_tokens.
        """
        return dict(self._usage)

    def _scorer_tokens(self) -> int:
        """Input tokens the decision model has read so far."""
        if self._decision_model is None:
            return 0

        return self._decision_model.usage.get("input_tokens", 0)

    def _start(self, episode: _Episode, agent: Agent) -> _Member:
        """Register an agent in the run and start its thread; holds the lock."""
        member = _Member(name=agent.agent_name, source=agent)
        episode.members[member.name] = member
        thread = threading.Thread(
            target=bind_context(self._work),
            args=(episode, member),
            name=f"feed-swarm-{member.name}",
            daemon=True,
        )
        episode.threads.append(thread)
        thread.start()
        return member

    def _wait(self, episode: _Episode) -> None:
        """Block until every agent thread has ended, including late joiners."""
        while True:
            with episode.cond:
                alive = [
                    thread
                    for thread in episode.threads
                    if thread.is_alive()
                ]
                if not alive:
                    episode.phase = "done"
                    return

            for thread in alive:
                thread.join()

    def _work(self, episode: _Episode, member: _Member) -> None:
        """Run one agent: work, wait when done, wake on a post that needs it.

        Args:
            episode: The run's shared state.
            member: The agent this thread runs.
        """
        turn, img = episode.task, episode.img

        try:
            member.agent = self._build_agent(episode, member)

            while True:
                member.agent.max_loops = self.max_loops - member.loops
                output = member.agent.run(turn, img=img)
                member.final = agent_answer(
                    member.agent, fallback=output
                )

                with episode.cond:
                    if member.loops >= self.max_loops:
                        break

                    member.status = "idle"
                    episode.cond.notify_all()

                    while (
                        episode.phase == "work"
                        and not self._wakes(member)
                        and not self._quiet(episode)
                    ):
                        episode.cond.wait(timeout=0.25)
                        episode.check_deadline()

                    if episode.phase != "work" or not self._wakes(
                        member
                    ):
                        break

                    member.status = "working"
                    turn, img = self._wake_turn(episode, member), None

            # Cut off in the middle of its work, so it has not said what it got done.
            if not member.replied:
                member.agent.max_loops = 1
                output = member.agent.run(CLOSING_PROMPT, img=None)
                member.final = agent_answer(
                    member.agent, fallback=output
                )
        except Exception as error:
            logger.error(
                f"{member.name} stopped with an error: {error}"
            )
            member.final = member.final or f"Error: {error}"
        finally:
            with episode.cond:
                member.status = "finished"
                episode.cond.notify_all()

    def _wakes(self, member: _Member) -> bool:
        """Whether a waiting agent has a post that should wake it."""
        if self.feed_mode == "broadcast":
            return bool(member.feed.items)

        return (
            self.feed_mode == "feed" and member.feed.urgent_count > 0
        )

    def _quiet(self, episode: _Episode) -> bool:
        """Whether nobody is working and nothing is left to deliver."""
        members = episode.members.values()

        return (
            episode.routing == 0
            and all(member.status != "working" for member in members)
            and not any(
                member.status == "idle" and self._wakes(member)
                for member in members
            )
        )

    def _build_agent(
        self, episode: _Episode, member: _Member
    ) -> Agent:
        """Copy an agent for this run, with the board tools and rules.

        The copy is rebuilt from the agent's constructor arguments, since
        agents hold locks and cannot be deep-copied.

        Args:
            episode: The run's shared state.
            member: The member whose agent is copied.

        Returns:
            The copy, which stops after each plain-text reply.
        """
        source = member.source
        parameters = inspect.signature(
            type(source).__init__
        ).parameters
        config = {
            name: getattr(source, name)
            for name, parameter in parameters.items()
            if name != "self"
            and parameter.kind
            not in (
                parameter.VAR_POSITIONAL,
                parameter.VAR_KEYWORD,
            )
            and hasattr(source, name)
        }

        # The copy builds its own client, with the board tools and rules.
        if isinstance(config.get("llm"), LiteLLM):
            config.pop("llm")

        own_prompt = getattr(source, "system_prompt", None) or ""
        config.update(
            tools=[
                *(getattr(source, "tools", None) or []),
                *self._board_tools(episode, member),
            ],
            tools_list_dictionary=list(
                getattr(source, "tools_list_dictionary", None) or []
            )
            or None,
            system_prompt=(
                f"{own_prompt}\n\n"
                f"{self._rules(episode, member.name)}"
            ).strip(),
            stopping_func=self._make_stop(episode, member),
            max_loops=self.max_loops,
            output_type="final",
            reasoning_prompt_on=False,
            # A retry re-runs every call in the turn, which would post twice.
            tool_retry_attempts=1,
        )
        return type(source)(**config)

    def _rules(self, episode: _Episode, name: str) -> str:
        """Write the board rules added to one agent's system prompt."""
        with episode.cond:
            teammates = [
                other for other in episode.members if other != name
            ]

        parts = [
            BOARD_RULES.format(
                agent_name=name, team_size=len(teammates) + 1
            )
        ]

        if 0 < len(teammates) <= MAX_LISTED_TEAMMATES:
            parts.append(
                TEAMMATES_LINE.format(names=", ".join(teammates))
            )

        parts.append(
            {
                "feed": FEED_RULES,
                "broadcast": BROADCAST_RULES,
                "pull": PULL_RULES,
            }[self.feed_mode]
        )
        parts.append(
            PULL_IDLE_RULES
            if self.feed_mode == "pull"
            else IDLE_RULES
        )
        return "\n\n".join(parts)

    def _make_stop(
        self, episode: _Episode, member: _Member
    ) -> Callable[[Any], bool]:
        """Build the check an agent runs after each model call.

        It ends the agent's turn on a plain-text reply, and otherwise adds
        any notice that is due to the agent's history before its next call.

        Args:
            episode: The run's shared state.
            member: The member the check belongs to.

        Returns:
            A stopping_func for the agent.
        """

        def should_stop(response: Any) -> bool:
            called_tools = isinstance(response, list) and bool(
                response
            )

            with episode.cond:
                member.loops += 1
                member.loops_since_board += 1
                member.replied = not called_tools

                if called_tools:
                    member.files.extend(
                        file_paths(json.dumps(response, default=str))
                    )

            episode.check_deadline()

            if (
                episode.phase != "work"
                or not called_tools
                or member.loops >= self.max_loops
            ):
                return True

            notice = self._notice(episode, member)

            if notice:
                member.agent.short_memory.add(
                    role=self.name, content=notice
                )

            return False

        return should_stop

    def _board_tools(
        self, episode: _Episode, member: _Member
    ) -> List[Callable[..., str]]:
        """Build the board tools one agent calls.

        Args:
            episode: The run's shared state.
            member: The member the tools post and read as.

        Returns:
            post_to_board, edit_post and search_board, plus check_feed in
            feed mode.
        """
        swarm = self

        def post_to_board(content: str, reply_to: str = "") -> str:
            """Post a message to the team's shared board.

            Args:
                content: The message. Write @Name to get one teammate's attention at once.
                reply_to: Id of the post this answers, such as p3. Leave empty for a new post.

            Returns:
                str: The new post's id.
            """
            return swarm._post(episode, member, content, reply_to)

        def edit_post(post_id: str, content: str) -> str:
            """Replace the text of one of your own posts on the shared board.

            Args:
                post_id: Id of your post, such as p3.
                content: The new text, which replaces the old text.

            Returns:
                str: Whether the post was changed.
            """
            return swarm._edit(episode, member, post_id, content)

        def check_feed() -> str:
            """Read the unread posts in your personal feed, most urgent first.

            Returns:
                str: Up to six posts, each shown to you once.
            """
            return swarm._check_feed(episode, member)

        def search_board(query: str = "") -> str:
            """Find posts on the shared board by keyword or by post id.

            Args:
                query: Keywords, or a post id such as p3 to read that post and its replies. Leave empty for the newest posts.

            Returns:
                str: Up to five matching posts.
            """
            return swarm._search(episode, member, query)

        tools = [post_to_board, edit_post, search_board]

        if self.feed_mode == "feed":
            tools.insert(2, check_feed)

        return [_safe(tool) for tool in tools]

    def _post(
        self,
        episode: _Episode,
        member: _Member,
        content: str,
        reply_to: str = "",
    ) -> str:
        """Add a post to the board and send it on its way to the others."""
        content = str(content or "").strip()
        parent_id = str(reply_to or "").strip() or None

        if not content:
            return "Nothing was posted: the post is empty."

        with episode.cond:
            if parent_id and parent_id not in episode.posts:
                return (
                    f"No post {parent_id!r}. Leave reply_to empty to "
                    "start a new post."
                )

            post = Post(
                id=f"p{len(episode.posts) + 1}",
                author=member.name,
                content=content,
                reply_to=parent_id,
                mentions=self._mentions(
                    episode, member.name, content
                ),
                created_at=round(
                    time.monotonic() - episode.started, 2
                ),
            )
            episode.posts[post.id] = post
            episode.stats["posts"] += 1
            member.feed.seen.add(post.id)
            member.focus = content
            member.loops_since_board = 0
            label = post.id + (
                f", reply to {parent_id}" if parent_id else ""
            )
            self.conversation.add(
                role=member.name, content=f"[{label}] {content}"
            )
            self._distribute(episode, post, resurface=False)

        if self.verbose:
            logger.info(f"[{post.id}] {member.name}: {content}")

        return f"Posted {post.id}."

    def _edit(
        self,
        episode: _Episode,
        member: _Member,
        post_id: str,
        content: str,
    ) -> str:
        """Change a post, and send it out again when the change is real."""
        post_id = str(post_id or "").strip()
        content = str(content or "").strip()

        if not content:
            return "Nothing was changed: the new text is empty."

        with episode.cond:
            post = episode.posts.get(post_id)

            if post is None:
                return f"No post {post_id!r}."

            if post.author != member.name:
                return "You can only edit your own posts."

            before, post.content, post.edited = (
                post.content,
                content,
                True,
            )
            episode.stats["edits"] += 1
            member.loops_since_board = 0

            if not is_substantive_edit(before, content):
                return (
                    f"Edited {post_id}. The change is minor, so "
                    "nobody is told again."
                )

            post.mentions = self._mentions(
                episode, member.name, content
            )
            member.focus = content
            self.conversation.add(
                role=member.name,
                content=f"[{post_id}, edited] {content}",
            )
            self._distribute(episode, post, resurface=True)

        return f"Edited {post_id}. Agents it matters to see the new text."

    def _check_feed(self, episode: _Episode, member: _Member) -> str:
        """Hand an agent the top of its feed and mark those posts read."""
        with episode.cond:
            items = member.feed.pop(MAX_ITEMS_PER_READ)
            member.loops_since_board = 0
            episode.stats["feed_reads"] += 1

            if (
                member.nudged_at is not None
                and member.loops - member.nudged_at <= 1
            ):
                episode.stats["nudges_answered"] += 1

            member.nudged_at = None

            if not items:
                return "No unread posts."

            episode.stats["nonempty_feed_reads"] += 1
            return self._digest(episode, member, "", items)

    def _search(
        self, episode: _Episode, member: _Member, query: str = ""
    ) -> str:
        """Return the posts that match a query, and mark them read."""
        query = str(query or "").strip()

        with episode.cond:
            posts = list(episode.posts.values())
            wanted = words(query)

            if query in episode.posts:
                found = [
                    post
                    for post in posts
                    if query in (post.id, post.reply_to)
                ]
            elif wanted:
                hits = [
                    (len(wanted & words(post.content)), index, post)
                    for index, post in enumerate(posts)
                ]
                found = [
                    post
                    for count, _, post in sorted(
                        hits, key=lambda hit: (-hit[0], -hit[1])
                    )
                    if count
                ]
            else:
                found = posts[::-1]

            found = found[:MAX_SEARCH_RESULTS]
            member.feed.mark_seen([post.id for post in found])
            member.loops_since_board = 0
            episode.stats["searches"] += 1

        if not found:
            return "No posts match."

        return "\n\n".join(render_post(post) for post in found)

    def _mentions(
        self, episode: _Episode, author: str, content: str
    ) -> List[str]:
        """Find the other agents a post names with @; holds the lock."""
        if "@" not in content:
            return []

        return [
            name
            for name in episode.members
            if name != author
            and re.search(rf"@{re.escape(name)}(?![\w-])", content)
        ]

    def _distribute(
        self, episode: _Episode, post: Post, resurface: bool
    ) -> None:
        """Send a post toward the other agents' feeds; holds the lock.

        Mentions and a reply to an agent's own post are urgent and skip
        scoring. The rest is scored off this thread in feed mode, queued
        for everyone in broadcast mode, and left on the board in pull mode.

        Args:
            episode: The run's shared state.
            post: The new or edited post.
            resurface: Queue it again for agents that already read it.
        """
        if self.feed_mode == "pull":
            return

        now = time.monotonic()
        parent = episode.posts.get(post.reply_to or "")
        direct = {name: "mention" for name in post.mentions}

        if parent is not None and parent.author != post.author:
            direct.setdefault(parent.author, "reply")

        for name, reason in direct.items():
            item = FeedItem(
                post_id=post.id,
                score=2.0 if reason == "mention" else 1.9,
                urgent=True,
                reason=reason,
                arrived_at=now,
            )
            if episode.members[name].feed.add(item, resurface):
                episode.stats["queued"] += 1
                episode.stats["urgent"] += 1

        others = [
            name
            for name, other in episode.members.items()
            if name != post.author
            and name not in direct
            and other.status != "finished"
        ]

        if self.feed_mode == "broadcast":
            for name in others:
                item = FeedItem(post.id, 1.0, False, "broadcast", now)
                if episode.members[name].feed.add(item, resurface):
                    episode.stats["queued"] += 1
        elif others:
            self._score_later(
                episode, post, others, resurface, "scored"
            )

        episode.cond.notify_all()

    def _score_later(
        self,
        episode: _Episode,
        post: Post,
        names: List[str],
        resurface: bool,
        reason: str,
    ) -> None:
        """Queue a post for scoring off the posting thread; holds the lock."""
        episode.routing += 1
        episode.pool.submit(
            self._route, episode, post, names, resurface, reason
        )

    def _route(
        self,
        episode: _Episode,
        post: Post,
        names: List[str],
        resurface: bool,
        reason: str,
    ) -> None:
        """Score a post against agents and queue it for those it matters to.

        Args:
            episode: The run's shared state.
            post: The post to score.
            names: The agents to score it against.
            resurface: Queue it again for agents that already read it.
            reason: Recorded on each feed entry: scored or seed.
        """
        try:
            with episode.cond:
                if episode.phase != "work":
                    return

                profiles = {
                    name: episode.members[name].profile()
                    for name in names
                }
                text = self._scorer_text(episode, post)

            scores = {
                name: keyword_score(post.content, profile)
                for name, profile in profiles.items()
            }
            shortlist = list(profiles)
            failed = False

            if self._scorer is not None:
                shortlist = sorted(
                    shortlist, key=scores.get, reverse=True
                )[: self.max_candidates]

                try:
                    answers = self._scorer(
                        text,
                        {name: profiles[name] for name in shortlist},
                    )
                    for name in shortlist:
                        if name in answers:
                            scores[name] = min(
                                2.0, max(0.0, float(answers[name]))
                            )
                except Exception as error:
                    failed = True
                    logger.warning(
                        f"Scoring {post.id} failed, so keywords "
                        f"decided where it goes: {error}"
                    )

            self._enqueue(
                episode, post, scores, shortlist, resurface, reason
            )

            with episode.cond:
                episode.stats["scorer_calls"] += (
                    self._scorer is not None
                )
                episode.stats["scorer_fallbacks"] += failed
        except Exception as error:
            logger.error(f"Routing {post.id} failed: {error}")
        finally:
            with episode.cond:
                episode.routing -= 1
                episode.cond.notify_all()

    def _enqueue(
        self,
        episode: _Episode,
        post: Post,
        scores: Dict[str, float],
        shortlist: List[str],
        resurface: bool,
        reason: str,
    ) -> None:
        """Put a scored post in the feeds of the agents it clears the bar for."""
        now = time.monotonic()
        asked = set(shortlist)
        delivered_to = []

        with episode.cond:
            for name, score in scores.items():
                episode.stats["evaluated"] += 1

                if name not in asked or score < self.queue_threshold:
                    episode.stats["filtered"] += 1
                    continue

                item = FeedItem(
                    post_id=post.id,
                    score=round(score, 2),
                    urgent=score >= self.urgent_threshold,
                    reason=reason,
                    arrived_at=now,
                )
                if episode.members[name].feed.add(item, resurface):
                    episode.stats["queued"] += 1
                    episode.stats["urgent"] += item.urgent
                    delivered_to.append(f"{name} ({item.score})")

        if self.verbose:
            logger.info(
                f"[{post.id}] queued for "
                f"{', '.join(delivered_to) or 'nobody'}; dropped for "
                f"{len(scores) - len(delivered_to)}"
            )

    def _scorer_text(self, episode: _Episode, post: Post) -> str:
        """Format a post for the scorer, with the post it answers; holds the lock."""
        lines = [
            f"[{post.id}] by {post.author}"
            + (" (edited, score the new text)" if post.edited else "")
        ]
        parent = episode.posts.get(post.reply_to or "")

        if parent is not None:
            lines.append(
                f"Replying to [{parent.id}] by {parent.author}: "
                f"{' '.join(parent.content.split())[:PROFILE_CHARS]}"
            )

        lines.append(f"Body: {' '.join(post.content.split())[:1100]}")
        return "\n".join(lines)

    def _notice(
        self, episode: _Episode, member: _Member
    ) -> Optional[str]:
        """Write what a working agent should be told before its next call.

        Args:
            episode: The run's shared state.
            member: The working agent.

        Returns:
            Urgent posts in full, a one-line nudge toward the feed, every
            queued post in broadcast mode, or None.
        """
        with episode.cond:
            feed = member.feed
            now = time.monotonic()

            if self.feed_mode == "broadcast":
                items = feed.pop(MAX_ITEMS_PER_READ)
                if not items:
                    return None
                episode.stats["pushes"] += 1
                return self._digest(
                    episode, member, BROADCAST_HEADER, items
                )

            due = feed.due(now, member.loops_since_board)

            if due == "urgent":
                items = feed.pop(
                    MAX_URGENT_PER_PUSH, urgent_only=True
                )
                feed.last_urgent_at = now
                episode.stats["urgent_pushes"] += 1
                return self._digest(
                    episode, member, URGENT_HEADER, items
                )

            if due == "nudge":
                feed.last_nudge_at = now
                feed.new_arrivals = 0
                member.nudged_at = member.loops
                episode.stats["nudges"] += 1
                count = len(feed.items)
                return NUDGE.format(
                    count=count,
                    plural="" if count == 1 else "s",
                    them="it" if count == 1 else "them",
                )

            return None

    def _wake_turn(self, episode: _Episode, member: _Member) -> str:
        """Write the turn that wakes a waiting agent; holds the lock."""
        feed_mode = self.feed_mode == "feed"
        items = member.feed.pop(
            MAX_ITEMS_PER_READ, urgent_only=feed_mode
        )
        member.feed.last_urgent_at = time.monotonic()
        episode.stats["wakes"] += 1
        return self._digest(
            episode,
            member,
            WAKE_HEADER if feed_mode else BROADCAST_HEADER,
            items,
        )

    def _digest(
        self,
        episode: _Episode,
        member: _Member,
        header: str,
        items: List[FeedItem],
    ) -> str:
        """Render feed entries for an agent to read; holds the lock."""
        episode.stats["delivered"] += len(items)
        parts = [header] if header else []
        parts.extend(
            render_post(episode.posts[item.post_id], item)
            for item in items
        )

        if member.feed.items and self.feed_mode == "feed":
            parts.append(
                MORE_UNREAD.format(count=len(member.feed.items))
            )

        return "\n\n".join(parts)

    def _record(self, episode: _Episode) -> None:
        """Keep the run's board, replies, counts and token usage."""
        members = list(episode.members.values())
        self.results = {
            member.name: member.final
            for member in members
            if member.final
        }

        for name, final in self.results.items():
            self.conversation.add(role=name, content=final)

        run_usage = total_usage(
            [member.agent for member in members if member.agent]
        )
        for key in self._usage:
            self._usage[key] += run_usage.get(key, 0)

        counts = episode.stats
        evaluated = counts["evaluated"]
        self.posts = [asdict(post) for post in episode.posts.values()]
        self.stats = {
            "feed_mode": self.feed_mode,
            "agents": len(members),
            "posts": counts["posts"],
            "edits": counts["edits"],
            "evaluated": evaluated,
            "queued": counts["queued"],
            "urgent": counts["urgent"],
            "filtered": counts["filtered"],
            "filter_rate": (
                round(counts["filtered"] / evaluated, 3)
                if evaluated
                else None
            ),
            "seeded": counts["seeded"],
            "scorer_calls": counts["scorer_calls"],
            "scorer_fallbacks": counts["scorer_fallbacks"],
            "nudges": counts["nudges"],
            "nudges_answered": counts["nudges_answered"],
            "urgent_pushes": counts["urgent_pushes"],
            "pushes": counts["pushes"],
            "wakes": counts["wakes"],
            "feed_reads": counts["feed_reads"],
            "nonempty_feed_reads": counts["nonempty_feed_reads"],
            "searches": counts["searches"],
            "delivered": counts["delivered"],
            "model_calls": {
                member.name: member.loops for member in members
            },
            "elapsed_seconds": round(
                time.monotonic() - episode.started, 2
            ),
        }
