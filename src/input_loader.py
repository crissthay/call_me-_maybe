"""Read and validate the two JSON input files."""
import json
from pathlib import Path
from typing import cast, Any
from pydantic import TypeAdapter

from .classes import Function, PromptTest


def read_json_func(json_path: str | Path) -> list[Function]:
    """Read functions_definition.json and validate it.

    Args:
        json_path: path to the functions definition file.

    Returns:
        The list of validated Function objects.
    """
    with open(json_path, 'r', encoding='utf-8') as arch:
        lists = json.load(arch, object_pairs_hook=reject_duplicates)
    return cast(
        list[Function],
        TypeAdapter(list[Function]).validate_python(lists)
        )


def read_json_prompt(json_path: str | Path) -> list[PromptTest]:
    """Read function_calling_tests.json and validate it.

    Args:
        json_path: path to the prompts file.

    Returns:
        The list of validated PromptTest objects.
    """
    with open(json_path, 'r', encoding='utf-8') as arch:
        lists = json.load(arch)
    return cast(
        list[PromptTest],
        TypeAdapter(list[PromptTest]).validate_python(lists)
        )


def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise json.JSONDecodeError(
                f"Duplicate key: {key}",
                "functions_definition.json",
                0
            )
        result[key] = value

    return result
