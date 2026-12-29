import base64
import threading
from typing import Any, Callable, Dict, List, Optional

from swarms.structs.conversation import Conversation
from swarms.utils.image_file_b64 import (
    TextWithImages,
    _mime_from_bytes,
    get_image_base64,
)


def _load_image(source: str) -> str:
    """Return a web image's URL as is, and any other image as a data URI.

    Args:
        source: A URL, file path, data URI or base64 string.

    Returns:
        str: The URL or data URI.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the source is not a PNG, JPEG, GIF or WebP image.
    """
    if source.startswith(("http://", "https://")):
        return source

    uri = get_image_base64(source)
    head = base64.b64decode(uri.partition(",")[2][:64])
    if _mime_from_bytes(head) is None:
        raise ValueError(
            f"{source[:80]!r} is not a PNG, JPEG, GIF or WebP image"
        )
    return uri


class Threads:
    """A feed of threads that agents start and follow up on, like posts on X.

    Each thread is a Conversation: an opening post and its follow-ups. A post
    holds text, images or both. An agent that reads a thread sees its images,
    so give the tools to agents whose model supports vision if images are
    posted. The feed lives in memory.

    Args:
        name: The feed's name.

    Example:
        >>> feed = Threads(name="design")
        >>> designer = Agent(
        ...     agent_name="Designer",
        ...     tools=feed.agent_tools,
        ...     max_loops=2,
        ... )
        >>> designer.run("Start a thread about the logo in logo.png")
        >>> feed.threads()
    """

    def __init__(self, name: str = "threads"):
        self.name = name
        self._threads: Dict[str, Conversation] = {}
        self._lock = threading.RLock()

    def create_thread(
        self,
        author: str,
        content: str = "",
        images: Optional[List[str]] = None,
    ) -> str:
        """Start a thread with an opening post.

        Args:
            author: Who is posting.
            content: The post's text.
            images: Image URLs, file paths, data URIs or base64 strings.

        Returns:
            str: The new thread's id.

        Raises:
            OSError: If an image file cannot be read.
            ValueError: If the post is empty or an image is not valid.
        """
        with self._lock:
            thread_id = str(len(self._threads) + 1)
            thread = Conversation(id=thread_id, time_enabled=True)
            self._post(thread, author, content, images)
            self._threads[thread_id] = thread

        return thread_id

    def follow_up(
        self,
        thread_id: str,
        author: str,
        content: str = "",
        images: Optional[List[str]] = None,
    ) -> None:
        """Add a post to a thread and move the thread to the top of the feed.

        Args:
            thread_id: The thread to post to.
            author: Who is posting.
            content: The post's text.
            images: Image URLs, file paths, data URIs or base64 strings.

        Raises:
            KeyError: If there is no thread with this id.
            OSError: If an image file cannot be read.
            ValueError: If the post is empty or an image is not valid.
        """
        with self._lock:
            self._post(
                self.thread(thread_id), author, content, images
            )
            self._threads[thread_id] = self._threads.pop(thread_id)

    def thread(self, thread_id: str) -> Conversation:
        """Return a thread's Conversation; each post's images are in its metadata.

        Args:
            thread_id: The thread's id.

        Returns:
            Conversation: The thread's posts, oldest first.

        Raises:
            KeyError: If there is no thread with this id.
        """
        with self._lock:
            if thread_id not in self._threads:
                raise KeyError(
                    f"No thread {thread_id!r} in {self.name!r}"
                )
            return self._threads[thread_id]

    def threads(self) -> List[Dict[str, Any]]:
        """List the threads, most recent activity first.

        Returns:
            List[Dict[str, Any]]: Each thread's id, author, opening text and
                number of posts.
        """
        with self._lock:
            newest_first = list(reversed(self._threads.items()))

        feed = []
        for thread_id, thread in newest_first:
            opening = thread.conversation_history[0]
            feed.append(
                {
                    "id": thread_id,
                    "author": opening["role"],
                    "content": opening["content"],
                    "posts": len(thread.conversation_history),
                }
            )
        return feed

    def return_history_as_string(self) -> str:
        """Return every post in every thread as one string.

        Returns:
            str: The threads in the order they were started, each with its
                posts oldest first and [image 1] where an image was posted.
        """
        with self._lock:
            thread_ids = sorted(self._threads, key=int)

        return "\n\n".join(
            f"Thread {thread_id}\n\n{self._read(thread_id)}"
            for thread_id in thread_ids
        )

    @property
    def agent_tools(self) -> List[Callable[..., str]]:
        """The tools agents use to start, find, read and follow up on threads.

        Pass them as Agent(tools=feed.agent_tools). Each agent that gets them
        signs its posts with its own agent_name.

        Returns:
            List[Callable[..., str]]: create_thread, list_threads, read_thread
                and follow_up.
        """
        return self._tools_for(None)

    @staticmethod
    def _post(
        thread: Conversation,
        author: str,
        content: str,
        images: Optional[List[str]],
    ) -> None:
        """Add one post to a thread's Conversation."""
        if not content and not images:
            raise ValueError("A post needs text or an image")

        if isinstance(images, str):
            images = [images]
        loaded = [_load_image(image) for image in images or []]
        thread.add(
            author,
            content,
            metadata={"images": loaded} if loaded else None,
        )

    def _read(self, thread_id: str) -> str:
        """Render a thread as text that carries the images of its posts."""
        posts, images = [], []

        for post in list(self.thread(thread_id).conversation_history):
            line = f"{post['role']}: {post['content']}"
            for image in post.get("metadata", {}).get("images", []):
                images.append(image)
                line += f" [image {len(images)}]"
            posts.append(line)

        return TextWithImages("\n\n".join(posts), images)

    def _tools_for(
        self, agent_name: Optional[str]
    ) -> List[Callable[..., str]]:
        """Build the tools, signed with agent_name.

        Args:
            agent_name: The agent the tools post as. None until an Agent binds them.

        Returns:
            List[Callable[..., str]]: The tools, each with a bind_agent hook.
        """
        feed = self

        def attempt(action: Callable[[], str]) -> str:
            """Run one tool's work, giving the model any error as text."""
            if agent_name is None:
                return "Pass these tools with Agent(tools=feed.agent_tools)."
            try:
                return action()
            except (KeyError, OSError, ValueError) as error:
                return f"Error: {error}"

        def create_thread(
            content: str = "", images: Optional[List[str]] = None
        ) -> str:
            """Start a new thread with a post of text, images or both.

            Args:
                content: The text of the post.
                images: URLs or file paths of images to post.

            Returns:
                str: The new thread's id.
            """
            return attempt(
                lambda: "Created thread "
                + feed.create_thread(agent_name, content, images)
            )

        def list_threads() -> str:
            """List every thread, most recent activity first.

            Returns:
                str: One line per thread with its id, author, number of posts and opening text.
            """
            return attempt(
                lambda: "\n".join(
                    f"{t['id']} | by {t['author']} | {t['posts']} posts"
                    f" | {t['content'][:200]}"
                    for t in feed.threads()
                )
                or "There are no threads yet."
            )

        def read_thread(thread_id: str) -> str:
            """Read every post in one thread and see its images.

            Args:
                thread_id: The id of the thread to read.

            Returns:
                str: The posts, oldest first.
            """
            return attempt(lambda: feed._read(thread_id))

        def follow_up(
            thread_id: str,
            content: str = "",
            images: Optional[List[str]] = None,
        ) -> str:
            """Post a follow-up of text, images or both in one thread.

            Args:
                thread_id: The id of the thread to post in.
                content: The text of the post.
                images: URLs or file paths of images to post.

            Returns:
                str: Whether the follow-up was posted.
            """

            def post() -> str:
                feed.follow_up(thread_id, agent_name, content, images)
                return f"Posted in thread {thread_id}"

            return attempt(post)

        tools = [create_thread, list_threads, read_thread, follow_up]

        # Agent calls bind_agent with its own name when it sets up its tools.
        for index, tool in enumerate(tools):
            tool.bind_agent = (
                lambda name, index=index: feed._tools_for(name)[index]
            )

        return tools
