import json
import os
import re
import shutil
import tempfile
from typing import Any, Optional

from swarms.utils.loguru_logger import initialize_logger

logger = initialize_logger(log_folder="file_processing")


def zip_workspace(
    workspace_path: str, output_filename: str
) -> Optional[str]:
    """
    Zip a workspace directory and return the path to the archive.

    Args:
        workspace_path (str): The directory to zip.
        output_filename (str): Where to write the archive, with or without
            a .zip extension. A bare name is resolved against the current
            working directory.

    Returns:
        Optional[str]: The path to the archive, or None if zipping failed.
    """
    if output_filename.endswith(".zip"):
        output_filename = output_filename[: -len(".zip")]

    base_output_path = os.path.abspath(output_filename)

    try:
        return shutil.make_archive(
            base_output_path, "zip", workspace_path
        )
    except Exception as e:
        logger.error(f"Failed to zip workspace: {e}")
        return None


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


def load_json(json_string: str):
    """
    Loads a JSON string and returns the corresponding Python object.

    Args:
        json_string (str): The JSON string to be loaded.

    Returns:
        object: The Python object representing the JSON data.
    """
    try:
        json_data = json.loads(json_string)
        return json_data
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode JSON: {e}")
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


def zip_folders(
    folder1_path: str, folder2_path: str, zip_file_path: str
):
    """
    Zip two folders into a single zip file.

    Args:
        folder1_path (str): Path to the first folder.
        folder2_path (str): Path to the second folder.
        zip_file_path (str): Path to the output zip file.

    Returns:
        None
    """
    folder1_path = os.path.normpath(folder1_path)
    folder2_path = os.path.normpath(folder2_path)

    try:
        # Create a temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Copy both folders into the temporary directory
            shutil.copytree(
                folder1_path,
                os.path.join(
                    temp_dir, os.path.basename(folder1_path)
                ),
            )
            shutil.copytree(
                folder2_path,
                os.path.join(
                    temp_dir, os.path.basename(folder2_path)
                ),
            )
            # Create a zip file that contains the temporary directory
            shutil.make_archive(zip_file_path, "zip", temp_dir)
    except Exception as e:
        logger.error(f"Failed to zip folders: {e}")
        return None
