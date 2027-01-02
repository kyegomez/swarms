import base64
import os

import pytest

from swarms.utils import image_file_b64, litellm_wrapper
from swarms.utils.image_file_b64 import (
    get_image_base64,
    is_base64_encoded,
    save_base64_as_image,
)

PDF_URI = "data:application/pdf;base64,JVBERi0="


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
    "source",
    [
        "data:APPLICATION/PDF;name=a.pdf;base64,JVBERi0=",
        "https://a.example/b.pdf?sig=1",
    ],
)
def test_pdf_is_sent_as_a_file_part(monkeypatch, source):
    monkeypatch.setattr(
        image_file_b64, "_fetch_image_url", lambda url: b"%PDF-"
    )
    monkeypatch.setattr(
        litellm_wrapper, "_model_supports_vision", lambda m: True
    )
    llm = litellm_wrapper.LiteLLM(model_name="claude-sonnet-4-6")

    assert llm._build_image_block(source) == {
        "type": "file",
        "file": {"file_data": PDF_URI, "filename": "document.pdf"},
    }


@pytest.mark.parametrize(
    "source", ["data:text/csv;base64,aGk=", "data:application/pdf,x"]
)
def test_unsupported_data_uri_is_rejected(source):
    with pytest.raises(ValueError, match="Unsupported data URI"):
        get_image_base64(source)
