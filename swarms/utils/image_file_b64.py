import base64
import ipaddress
import socket
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import urljoin, urlparse


class TextWithImages(str):
    """Text a tool returns together with images the model should see.

    Args:
        text (str): The tool's text output.
        images (Sequence[str]): Image URLs or data URIs.
    """

    def __new__(
        cls, text: str, images: Sequence[str] = ()
    ) -> "TextWithImages":
        output = super().__new__(cls, text)
        output.images = list(images)
        return output


def _ip_is_blocked(addr: ipaddress._BaseAddress) -> bool:
    """Return True if the address must not be reached over the network.

    Args:
        addr (ipaddress._BaseAddress): The address to check.

    Returns:
        bool: True for loopback, private, link-local, reserved,
            unspecified, or multicast addresses.
    """
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    sixtofour = getattr(addr, "sixtofour", None)
    if sixtofour is not None:
        addr = sixtofour

    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
        or addr.is_multicast
    )


def _is_safe_url(url: str) -> bool:
    """Return True if the URL is http or https and resolves only to public IPs.

    Args:
        url (str): The URL to check.

    Returns:
        bool: True if the URL is safe to fetch.
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False

        host = (parsed.hostname or "").strip()
        if not host or host.lower() == "localhost":
            return False

        # A literal IP in any notation ipaddress accepts is judged directly
        try:
            return not _ip_is_blocked(ipaddress.ip_address(host))
        except ValueError:
            pass  # a hostname — resolve it below.

        # Resolve the hostname and require EVERY answer to be public.
        try:
            infos = socket.getaddrinfo(host, None)
        except socket.gaierror:
            return False  # cannot resolve — do not fetch.

        resolved = {info[4][0] for info in infos}
        if not resolved:
            return False

        for ip in resolved:
            try:
                if _ip_is_blocked(ipaddress.ip_address(ip)):
                    return False
            except ValueError:
                return False

        return True
    except Exception:
        return False


def _mime_from_bytes(data: bytes) -> Optional[str]:
    """Return the image MIME type from magic bytes, or None.

    Args:
        data (bytes): The image bytes.

    Returns:
        Optional[str]: The MIME type, or None if it is not recognised.
    """
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


_MAX_REDIRECTS = 5
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


@lru_cache(maxsize=32)
def _fetch_image_url(url: str) -> bytes:
    """Fetch an image from a URL, following redirects that pass the URL check.

    Args:
        url (str): The image URL.

    Returns:
        bytes: The image bytes.

    Raises:
        ValueError: If the URL is blocked, there are too many redirects,
            or the image is over 20 MB.
        requests.HTTPError: If the request fails.
    """
    import requests

    target = url
    for _ in range(_MAX_REDIRECTS + 1):
        if not _is_safe_url(target):
            raise ValueError(
                f"Blocked URL '{target}': only external HTTP/HTTPS URLs are permitted."
            )
        response = requests.get(
            target, timeout=30, allow_redirects=False, stream=True
        )
        if not response.is_redirect:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(65536):
                data += chunk
                if len(data) > _MAX_IMAGE_BYTES:
                    raise ValueError(
                        f"Image at '{url}' is larger than {_MAX_IMAGE_BYTES} bytes."
                    )
            return bytes(data)
        target = urljoin(target, response.headers["location"])
    raise ValueError(
        f"Too many redirects fetching '{url}' (limit {_MAX_REDIRECTS})."
    )


def is_base64_encoded(image_source: str) -> bool:
    """Return True if the string is a data URI or raw base64.

    Args:
        image_source (str): The string to check.

    Returns:
        bool: True if the string appears to be base64 encoded.
    """
    # Check if it's a data URI
    if image_source.startswith("data:image"):
        return True

    try:
        decoded = base64.b64decode(image_source, validate=True)
    except ValueError:
        return False

    if len(image_source) > 100:
        return True
    return _mime_from_bytes(decoded) is not None


def file_extension(source: str) -> str:
    """Return the lowercase extension of a path or URL.

    Args:
        source: A file path or URL. A URL's query string is ignored.

    Returns:
        The extension with its leading dot, or an empty string.
    """
    if source.startswith(("http://", "https://")):
        source = urlparse(source).path
    return Path(source).suffix.lower()


def get_image_base64(image_source: str) -> str:
    """Return the image or PDF as a base64 data URI.

    Args:
        image_source (str): A file path, URL, data URI, or raw base64 string.

    Returns:
        str: The image as a data URI.

    Raises:
        requests.HTTPError: If fetching the image from a URL fails.
        FileNotFoundError: If the local image file does not exist.
        ValueError: If the URL is blocked, the base64 string is
            invalid, or a data URI is neither an image nor a base64 PDF.
    """
    # If already an image data URI, return as-is
    if image_source[:10].lower() == "data:image":
        return image_source

    # A PDF data URI is rewritten so providers get the plain media type.
    if image_source[:5].lower() == "data:":
        header, _, payload = image_source.partition(",")
        fields = header.lower().split(";")
        if (
            fields[0] == "data:application/pdf"
            and fields[-1] == "base64"
        ):
            return f"data:application/pdf;base64,{payload}"
        raise ValueError(
            f"Unsupported data URI '{header}': only images and base64 PDFs are accepted."
        )

    # Check if it's a raw base64 string (without data URI prefix)
    if is_base64_encoded(
        image_source
    ) and not image_source.startswith(("http://", "https://")):
        head = base64.b64decode(image_source[:16])
        mime_type = _mime_from_bytes(head) or "image/jpeg"
        return f"data:{mime_type};base64,{image_source}"

    # Handle URLs
    if image_source.startswith(("http://", "https://")):
        image_data = _fetch_image_url(image_source)
    else:
        # Assume it's a file path
        with open(image_source, "rb") as file:
            image_data = file.read()

    extension = file_extension(image_source)
    mime_type_mapping = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".svg": "image/svg+xml",
        ".pdf": "application/pdf",
    }
    mime_type = (
        mime_type_mapping.get(extension)
        or _mime_from_bytes(image_data)
        or "image/jpeg"
    )
    encoded_string = base64.b64encode(image_data).decode("utf-8")
    return f"data:{mime_type};base64,{encoded_string}"


def save_base64_as_image(
    base64_data: str,
    output_dir: str = "images",
) -> str:
    """Decode base64 image data and save it to a file.

    Args:
        base64_data (str): Raw base64 or a data URI.
        output_dir (str, optional): Directory to save the file. Defaults to
            "images". None uses the current working directory.

    Returns:
        str: The path of the saved image file.

    Raises:
        ValueError: If the base64 data is invalid.
        IOError: If the image cannot be written to disk.
    """
    import os

    if output_dir is None:
        output_dir = os.getcwd()

    os.makedirs(output_dir, exist_ok=True)

    base64_data = "".join(base64_data.split())
    if base64_data.startswith("data:image"):
        try:
            header, encoded_data = base64_data.split(",", 1)
            mime_type = header.split(":")[1].split(";")[0]
        except (ValueError, IndexError):
            raise ValueError("Invalid data URI format")
    else:
        encoded_data = base64_data
        mime_type = "image/jpeg"

    mime_to_extension = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
        "image/svg+xml": ".svg",
    }
    extension = mime_to_extension.get(mime_type, ".jpg")
    filename = f"{uuid.uuid4()}{extension}"
    file_path = os.path.join(output_dir, filename)

    try:
        image_data = base64.b64decode(encoded_data, validate=True)
    except ValueError as e:
        raise ValueError(f"Invalid base64 image data: {e}") from e

    try:
        with open(file_path, "wb") as f:
            f.write(image_data)
    except OSError as e:
        raise IOError(f"Failed to save image: {e}") from e

    return file_path
