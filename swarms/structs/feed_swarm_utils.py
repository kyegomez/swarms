"""Posts, personal feeds and keyword scoring for FeedSwarm."""

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

FEED_CAPACITY = 32
MAX_POST_CHARS = 1500
NUDGE_GAP_SECONDS = 60.0
URGENT_GAP_SECONDS = 15.0
ARRIVAL_WINDOW_SECONDS = 120.0
BATCH_FILL_SLOPE = 0.45
MAX_BATCH = 8
MIN_LOOPS_BEFORE_NUDGE = 3

_WORD = re.compile(r"[a-z0-9_]{3,}")
_STOP_WORDS = frozenset(
    "the and for that this with from have has had are was were will not "
    "but you your can all any its into out about what when which their "
    "them they then than been being also more most some such only over "
    "under after before use used using agent agents task post".split()
)
_FILE_PATH = re.compile(
    r"(?:[\w.-]+/)*[\w.-]+\.(?:py|ts|tsx|js|jsx|c|h|cc|cpp|rs|go|java|rb|"
    r"lua|rst|md|json|ya?ml|toml|sh|sql|txt|csv|html|css)\b"
)


@dataclass
class Post:
    """One message on the shared board.

    Attributes:
        id: Short id agents use to reply, such as p3.
        author: Name of the agent that wrote it.
        content: The text.
        reply_to: Id of the post it answers, if any.
        mentions: Agents named with @ in the text.
        created_at: Seconds since the run started.
        edited: Whether the author changed it after posting.
    """

    id: str
    author: str
    content: str
    reply_to: Optional[str] = None
    mentions: List[str] = field(default_factory=list)
    created_at: float = 0.0
    edited: bool = False


@dataclass
class FeedItem:
    """One post waiting in one agent's feed.

    Attributes:
        post_id: The post.
        score: Relevance to the agent, from 0 to 2.
        urgent: Whether it is delivered at once instead of waiting.
        reason: Why it is here: mention, reply, scored, seed or broadcast.
        arrived_at: Clock time it entered the feed.
    """

    post_id: str
    score: float
    urgent: bool
    reason: str
    arrived_at: float


class PersonalFeed:
    """One agent's unread posts, most urgent and most relevant first.

    Args:
        capacity: Most posts kept; the least relevant is dropped past it.
    """

    def __init__(self, capacity: int = FEED_CAPACITY) -> None:
        self.capacity = capacity
        self.items: Dict[str, FeedItem] = {}
        self.seen: Set[str] = set()
        self.arrivals: List[float] = []
        self.new_arrivals = 0
        self.new_urgent = 0
        self.mentioned = False
        self.last_nudge_at: Optional[float] = None
        self.last_urgent_at: Optional[float] = None

    def add(self, item: FeedItem, resurface: bool = False) -> bool:
        """Queue a post the agent has not read.

        Args:
            item: The post and its score.
            resurface: Queue it again even if the agent already read it,
                as for an edited post.

        Returns:
            Whether the feed changed.
        """
        if item.post_id in self.seen and not resurface:
            return False

        queued = self.items.get(item.post_id)
        upgrade = queued is not None and item.urgent > queued.urgent

        if queued is not None and not (upgrade or resurface):
            return False

        self.seen.discard(item.post_id)
        self.items[item.post_id] = item
        self.arrivals.append(item.arrived_at)
        self.new_arrivals += 1

        if item.urgent:
            self.new_urgent += 1
            self.mentioned = (
                self.mentioned or item.reason == "mention"
            )

        if len(self.items) > self.capacity:
            least = min(
                self.items.values(),
                key=lambda entry: (
                    entry.urgent,
                    entry.score,
                    entry.arrived_at,
                ),
            )
            del self.items[least.post_id]

        return True

    def pop(
        self, limit: int, urgent_only: bool = False
    ) -> List[FeedItem]:
        """Take the top posts out of the feed and mark them read.

        Args:
            limit: Most posts to take.
            urgent_only: Take urgent posts only.

        Returns:
            The posts, urgent first, then by score, then oldest first.
        """
        ranked = sorted(
            (
                entry
                for entry in self.items.values()
                if entry.urgent or not urgent_only
            ),
            key=lambda entry: (
                not entry.urgent,
                -entry.score,
                entry.arrived_at,
            ),
        )[:limit]

        for entry in ranked:
            del self.items[entry.post_id]
            self.seen.add(entry.post_id)

        self.new_arrivals = min(self.new_arrivals, len(self.items))
        self.new_urgent = min(self.new_urgent, self.urgent_count)
        self.mentioned = self.mentioned and self.new_urgent > 0
        return ranked

    def mark_seen(self, post_ids: List[str]) -> None:
        """Record posts the agent read some other way, and unqueue them.

        Args:
            post_ids: The posts it read.
        """
        for post_id in post_ids:
            self.items.pop(post_id, None)
            self.seen.add(post_id)

    @property
    def urgent_count(self) -> int:
        """Number of urgent posts waiting."""
        return sum(entry.urgent for entry in self.items.values())

    def batch_threshold(self, now: float) -> int:
        """Unread posts needed before a routine nudge.

        One post is enough on a quiet feed; a busy feed needs more, so an
        agent is not nudged for every arrival.

        Args:
            now: The current clock time.

        Returns:
            A count from 1 to MAX_BATCH.
        """
        self.arrivals = [
            at
            for at in self.arrivals
            if now - at <= ARRIVAL_WINDOW_SECONDS
        ]
        wanted = math.ceil(len(self.arrivals) * BATCH_FILL_SLOPE)
        return max(1, min(MAX_BATCH, wanted))

    def due(
        self, now: float, loops_since_board: int
    ) -> Optional[str]:
        """Decide whether to interrupt a working agent between model calls.

        Args:
            now: The current clock time.
            loops_since_board: Model calls since the agent last used the
                board.

        Returns:
            urgent to deliver urgent posts in full, nudge to send one line
            pointing at the feed, or None to leave the agent alone.
        """
        if not self.items:
            return None

        urgent_gap_passed = (
            self.last_urgent_at is None
            or now - self.last_urgent_at >= URGENT_GAP_SECONDS
        )

        if (
            self.new_urgent
            and self.urgent_count
            and (self.mentioned or urgent_gap_passed)
        ):
            return "urgent"

        needed = self.batch_threshold(now)
        nudge_gap_passed = (
            self.last_nudge_at is None
            or now - self.last_nudge_at >= NUDGE_GAP_SECONDS
        )

        if (
            loops_since_board >= MIN_LOOPS_BEFORE_NUDGE
            and self.new_arrivals >= needed
            and len(self.items) >= needed
            and nudge_gap_passed
        ):
            return "nudge"

        return None


def words(text: str) -> Set[str]:
    """Lowercase words of three or more characters, without stop words."""
    return {
        word
        for word in _WORD.findall((text or "").lower())
        if word not in _STOP_WORDS
    }


def keyword_score(post: str, profile: str) -> float:
    """Score a post against an agent's profile by the words they share.

    A rough stand-in for the decision model, used to shortlist agents on a
    large team and when the model is off or fails.

    Args:
        post: The post text.
        profile: The agent's role, current work and files.

    Returns:
        A score from 0 to 2.
    """
    post_words, profile_words = words(post), words(profile)

    if not post_words or not profile_words:
        return 0.0

    shared = len(post_words & profile_words)
    return min(2.0, 2.0 * shared / max(4, min(len(post_words), 12)))


def is_substantive_edit(before: str, after: str) -> bool:
    """Tell a real change to a post from a typo fix.

    Args:
        before: The text before the edit.
        after: The text after the edit.

    Returns:
        False when at most three words changed and they are under 8
        percent of the words in both versions.
    """
    old_words, new_words = words(before), words(after)
    changed = len(old_words ^ new_words)
    total = len(old_words | new_words)

    if not total:
        return before.strip() != after.strip()

    return changed > 3 or changed / total >= 0.08


def file_paths(text: str) -> List[str]:
    """Find file paths in text, such as tool call arguments.

    Args:
        text: Any text.

    Returns:
        The paths, in order, without repeats.
    """
    return list(dict.fromkeys(_FILE_PATH.findall(text or "")))


def render_post(post: Post, item: Optional[FeedItem] = None) -> str:
    """Format a post for an agent to read.

    Args:
        post: The post.
        item: Its feed entry, when it is read from a feed.

    Returns:
        A header line with the id and author, then the text.
    """
    header = f"[{post.id}] {post.author}"

    if post.reply_to:
        header += f", replying to {post.reply_to}"

    if post.edited:
        header += " (edited)"

    if item is not None and item.urgent:
        header += f" | urgent: {item.reason}"

    content = post.content

    if len(content) > MAX_POST_CHARS:
        content = content[: MAX_POST_CHARS - 1].rstrip() + "…"

    return f"{header}\n{content}"
