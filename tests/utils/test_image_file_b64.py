import base64
import os
from types import SimpleNamespace

import pytest

from swarms.utils import image_file_b64, litellm_wrapper, llm_backend
from swarms.utils.image_file_b64 import (
    get_image_base64,
    is_base64_encoded,
    save_base64_as_image,
)
from swarms.utils.litellm_wrapper import LiteLLM

PDF_URI = "data:application/pdf;base64,JVBERi0="
PNG_URI = "data:image/png;base64,iVBORw0KGgo="
PNG_PART = {
    "type": "image_url",
    "image_url": {"url": PNG_URI, "format": "image/png"},
}
PDF_PART = {
    "type": "file",
    "file": {"file_data": PDF_URI, "filename": "document.pdf"},
}


@pytest.mark.parametrize("size", [300, 301, 302])
def test_raw_base64_becomes_a_data_uri(size):
    raw = base64.b64encode(os.urandom(size)).decode()

    assert get_image_base64(raw) == f"data:image/jpeg;base64,{raw}"


@pytest.mark.parametrize(
    "header, mime_type",
    [
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF89a", "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"\xff\xd8\xff\xe0", "image/jpeg"),
    ],
)
def test_raw_base64_is_labelled_with_its_real_format(
    header, mime_type
):
    raw = base64.b64encode(header + os.urandom(300)).decode()

    assert get_image_base64(raw) == f"data:{mime_type};base64,{raw}"


# 1x1 PNG, GIF: both encode to 100 characters or fewer.
SHORT_RAW_IMAGES = [
    (
        (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        ),
        "image/png",
    ),
    (
        "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==",
        "image/gif",
    ),
]


@pytest.mark.parametrize("raw, mime_type", SHORT_RAW_IMAGES)
def test_short_raw_base64_image_is_recognised(raw, mime_type):
    assert len(raw) <= 100
    assert is_base64_encoded(raw) is True
    assert get_image_base64(raw) == f"data:{mime_type};base64,{raw}"


def test_short_non_image_base64_is_not_recognised():
    assert is_base64_encoded("test") is False


@pytest.mark.parametrize(
    "payload, mime_type",
    [
        (b"\x89PNG\r\n\x1a\nrest", "image/png"),
        (b"GIF89arest", "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 rest", "image/webp"),
        (b"\xff\xd8\xff\xe0rest", "image/jpeg"),
    ],
)
def test_url_without_extension_uses_image_bytes_for_mime(
    monkeypatch, payload, mime_type
):
    monkeypatch.setattr(
        "swarms.utils.image_file_b64._fetch_image_url",
        lambda url: payload,
    )

    uri = get_image_base64("https://example.com/download")

    encoded = base64.b64encode(payload).decode()
    assert uri == f"data:{mime_type};base64,{encoded}"


class TestSaveBase64AsImage:
    def test_invalid_base64_is_rejected_as_valueerror(self, tmp_path):
        with pytest.raises(ValueError):
            save_base64_as_image(
                "abcd$efgh", output_dir=str(tmp_path)
            )

    def test_decode_failure_raises_valueerror_not_ioerror(
        self, tmp_path
    ):
        with pytest.raises(ValueError):
            save_base64_as_image("a", output_dir=str(tmp_path))


@pytest.mark.parametrize(
    "model, source, part",
    [
        ("gpt-4o", PNG_URI, PNG_PART),
        ("gpt-4o", PDF_URI, PDF_PART),
        ("gpt-4o", "minutes.pdf", PDF_PART),
        ("gpt-4o", "https://a.example/b.pdf?sig=1", PDF_PART),
        ("anthropic/claude-sonnet-4-20250514", PDF_URI, PDF_PART),
        (
            "anthropic/claude-sonnet-4-20250514",
            "data:application/pdf;name=a.pdf;base64,JVBERi0=",
            PDF_PART,
        ),
        (
            "anthropic/claude-sonnet-4-20250514",
            "data:APPLICATION/PDF;base64,JVBERi0=",
            PDF_PART,
        ),
    ],
)
def test_pdf_input_is_sent_as_a_file_part(
    tmp_path, monkeypatch, model, source, part
):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content="ok", tool_calls=None)
        choice = SimpleNamespace(
            message=message, finish_reason="stop"
        )
        return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(litellm_wrapper, "completion", completion)
    monkeypatch.setattr(
        llm_backend,
        "supports_vision",
        lambda model: True,
        raising=False,
    )
    monkeypatch.setattr(
        image_file_b64, "_fetch_image_url", lambda url: b"%PDF-"
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "minutes.pdf").write_bytes(b"%PDF-")

    LiteLLM(model_name=model).run("Read this", img=source)

    assert calls[-1]["messages"][-1]["content"] == [
        {"type": "text", "text": "Read this"},
        part,
    ]


@pytest.mark.parametrize(
    "source",
    [
        "data:text/plain;base64,aGVsbG8=",
        "data:application/octet-stream;base64,JVBERi0=",
        "data:application/pdf,%25PDF-",
    ],
)
def test_unsupported_data_uri_is_rejected(source):
    with pytest.raises(ValueError, match="Unsupported data URI"):
        get_image_base64(source)
