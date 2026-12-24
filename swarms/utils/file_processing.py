import os
import re
from typing import Any

from swarms.utils.loguru_logger import initialize_logger

logger = initialize_logger(log_folder="file_processing")


def sanitize_file_path(file_path: str):
    """
    Cleans and sanitizes the file path to be valid for Windows.
    """
    try:
        sanitized_path = file_path.replace("`", "").strip()
        # Replace any invalid characters here with an underscore or remove them
        sanitized_path = re.sub(r'[<>:"/\\|?*]', "_", sanitized_path)
        return sanitized_path
    except Exception as e:
        logger.error(f"Failed to sanitize file path: {e}")
        return None


def create_file_in_folder(
    folder_path: str, file_name: str, content: Any
):
    """
    Creates a file in the specified folder with the given file name and content.

    Args:
        folder_path (str): The path of the folder where the file will be created.
        file_name (str): The name of the file to be created.
        content (str): The content to be written to the file.

    Returns:
        str: The path of the created file.

    Raises:
        ValueError: If file_name points outside folder_path.
    """
    file_path = os.path.join(folder_path, file_name)
    folder = os.path.realpath(folder_path)
    if (
        os.path.commonpath([folder, os.path.realpath(file_path)])
        != folder
    ):
        raise ValueError(f"{file_name} is outside {folder_path}")

    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as file:
            file.write(content)

        return file_path
    except Exception as e:
        logger.error(f"Failed to create file in folder: {e}")
        return None
