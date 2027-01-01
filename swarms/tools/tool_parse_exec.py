import json
from typing import Any, Callable, List

from swarms.utils.loguru_logger import initialize_logger

logger = initialize_logger(log_folder="tool_parse_exec")


def parse_and_execute_json(
    functions: List[Callable[..., Any]],
    json_string: str,
    verbose: bool = False,
    max_retries: int = 1,
) -> str:
    """
    Parses and executes a JSON string containing function names and parameters.

    Args:
        functions (List[Callable[..., Any]]): A list of callable functions.
        json_string (str): The JSON string to parse and execute.
        verbose (bool): Flag indicating whether to enable verbose logging.
        max_retries (int): Attempts per call. Defaults to 1, so a failing tool
            is not run again (it may have had side effects before failing).

    Returns:
        str: A JSON string with the results, or with an "error" key when the input can't be parsed or an unexpected error occurs.
    """
    if not functions or not json_string:
        raise ValueError("Functions and JSON string are required")

    try:
        # Ensure JSON string is stripped of extraneous whitespace
        json_string = json_string.strip()
        if not json_string:
            raise ValueError(
                "JSON string is empty after stripping whitespace"
            )

        function_dict = {func.__name__: func for func in functions}

        if verbose:
            logger.info(
                f"Available functions: {list(function_dict.keys())}"
            )
            logger.info(f"Processing JSON: {json_string}")

        try:
            data = json.loads(json_string)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format: {e}")
            return json.dumps(
                {"error": f"Invalid JSON format: {str(e)}"}, indent=4
            )

        function_list = []
        if "functions" in data:
            function_list = data["functions"]
        elif "function" in data:
            function_list = [data["function"]]
        else:
            function_list = [data]

        if isinstance(function_list, dict):
            function_list = [function_list]

        function_list = [f for f in function_list if f]

        if verbose:
            logger.info(f"Processing {len(function_list)} functions")

        results = {}

        for function_data in function_list:
            function_name = function_data.get("name")
            parameters = function_data.get("parameters", {})
            # One result per call: a second call to the same tool gets
            # "name (2)" instead of overwriting the first result.
            key, n = function_name, 1
            while key in results:
                n += 1
                key = f"{function_name} ({n})"

            if not function_name:
                logger.warning("Function data missing 'name' field")
                continue

            if verbose:
                logger.info(
                    f"Executing {function_name} with parameters: {parameters}"
                )

            if function_name not in function_dict:
                logger.warning(
                    f"Function '{function_name}' not found"
                )
                results[key] = "Error: Function not found"
                continue

            for attempt in range(max_retries):
                try:
                    result = function_dict[function_name](
                        **parameters
                    )
                    results[key] = str(result)
                    if verbose:
                        logger.info(
                            f"Result for {function_name}: {result}"
                        )
                    break
                except Exception as e:
                    logger.error(
                        f"Attempt {attempt + 1} failed for {function_name}: {e}"
                    )
                    if attempt == max_retries - 1:
                        results[key] = (
                            f"Error after {max_retries} attempts: {str(e)}"
                            if max_retries > 1
                            else f"Error: {str(e)}"
                        )

        data = {
            "results": results,
            "summary": "\n".join(
                f"{k}: {v}" for k, v in results.items()
            ),
        }

        return json.dumps(data, indent=4)

    except Exception as e:
        error = f"Unexpected error during execution: {str(e)}"
        logger.error(error)
        return json.dumps({"error": error}, indent=4)
