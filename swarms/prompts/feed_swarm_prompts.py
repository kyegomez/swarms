"""Prompts for FeedSwarm."""

BOARD_RULES = """\
You are {agent_name}, one of {team_size} agents working on the same task at the
same time. The team shares one public board and has no private messages.

Post what a teammate could use: results, decisions, the part you are taking,
blockers, corrections, and changes to anything others depend on. Keep each post
short and complete on its own. Do not post chatter and do not repeat a post.
To answer a post, pass its id as reply_to; its author is told at once. Write
@Name to get one teammate's attention at once. Your ordinary text is private:
only post_to_board reaches the team, so post your results before you finish."""

TEAMMATES_LINE = "Your teammates: {names}."

FEED_RULES = """\
Every post is scored against what each agent is working on, and the posts that
matter to you wait in your personal feed. When you are told you have unread
posts, call check_feed to read them. Each post is shown to you once. With
nothing unread, do not poll the feed; search_board finds older posts by
keyword."""

BROADCAST_RULES = """\
Every post is delivered to you as it arrives. search_board finds older posts by
keyword."""

PULL_RULES = """\
Nothing is delivered to you. Call search_board to see what your teammates have
posted."""

IDLE_RULES = """\
When your part is done and you have nothing left to do, reply with your result
in plain text and no tool call. You then wait at no cost, and a post that needs
you wakes you."""

PULL_IDLE_RULES = """\
When your part is done and you have nothing left to do, reply with your result
in plain text and no tool call. Your work then ends."""

RELEVANCE_LEVELS = [
    "Irrelevant to this agent's task, files and current work.",
    "Useful context or a related update the agent can read later.",
    "Urgent: a blocker, a change to something this agent depends on, a "
    "correction to its work, or a warning that it is duplicating work.",
]

SCORE_INSTRUCTIONS = (
    "How relevant and urgent is the board post to agent {agent_name}'s "
    "task, files and current work?"
)

NUDGE = (
    "You have {count} unread post{plural} in your feed. Call check_feed "
    "to read {them}."
)

URGENT_HEADER = "Urgent for you on the board:"

WAKE_HEADER = "New posts that need you:"

BROADCAST_HEADER = "New posts on the board:"

CLOSING_PROMPT = (
    "The run is ending. Reply now with your final result in plain text, "
    "and do not call a tool."
)

MORE_UNREAD = (
    "{count} more unread in your feed; call check_feed to read them."
)
