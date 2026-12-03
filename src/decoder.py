import json
import re
from typing import Any, cast

import numpy as np

from src.classes import Function, FunctionCallResult, TokenSets


MAX_NUMBER_TOKENS = 16


def load_vocab(path: str) -> dict[str, int]:
    """Load the model vocabulary from a JSON file.

    Args:
        path: Path to the vocabulary JSON file.

    Returns:
        A dictionary mapping each token to its corresponding ID.
    """
    with open(path, encoding="utf-8") as file:
        return cast(
            dict[str, int],
            json.load(file)
        )


def build_token_sets(vocab: dict[str, int]) -> TokenSets:
    """Group token IDs according to their content.

    Tokens are separated into numbers, strings, quotes and delimiters.

    Args:
        vocab: Dictionary mapping each token to its corresponding ID.

    Returns:
        A TokenSets object containing the different groups of token IDs.
    """
    number_ids: list[int] = []
    string_ids: list[int] = []
    quote_ids: list[int] = []
    stop_ids: list[int] = []

    for token, token_id in vocab.items():
        clean = token.replace("Ġ", " ").replace("Ċ", "\n").replace("ċ", "\n")
        if clean == '"':
            quote_ids.append(token_id)
        elif clean in (",", "}"):
            stop_ids.append(token_id)
        elif clean and all(char in "0123456789.-" for char in clean):
            number_ids.append(token_id)
        elif (
            clean.isprintable() and '"'
            not in clean
            and not token.startswith("<|")
        ):
            string_ids.append(token_id)

    return TokenSets(
        number_ids=number_ids,
        string_ids=string_ids,
        quote_ids=quote_ids,
        stop_ids=stop_ids,
    )


def encode_ids(model: Any, text: str) -> list[int]:
    """Convert text into a sequence of token IDs.

    Args:
        model: Language model that provides the tokenizer.
        text: Text to be converted into tokens.

    Returns:
        A list containing the token IDs corresponding to the text.
    """
    return cast(
        list[int],
        model.encode(text)[0].tolist()
    )


def best_allowed(logits: list[float], allowed_ids: list[int]) -> int:
    """Select the permitted token with the highest logit.

    Args:
        logits: Logit scores produced by the model.
        allowed_ids: IDs of the tokens that are allowed to be selected.

    Returns:
        The ID of the permitted token with the highest logit.

    Raises:
        ValueError: If there are no permitted tokens.
    """
    if not allowed_ids:
        raise ValueError("There are no permitted tokens.")

    scores = np.asarray(logits)
    ids = np.asarray(allowed_ids, dtype=int)
    return int(ids[np.argmax(scores[ids])])


def select_sequence(
    model: Any,
    context: list[int],
    candidates: list[list[int]],
) -> list[int]:
    """Select a complete candidate sequence using constrained decoding.

    At each step, the model selects a token from the ones allowed by
    the available candidates. Candidates that do not match the
    generated sequence are removed.

    Args:
        model: Language model used to obtain the logits.
        context: Token IDs representing the current context.
        candidates: Candidate sequences that can be selected.

    Returns:
        The token ID sequence corresponding to the selected candidate.

    Raises:
        ValueError: If the model cannot select a valid candidate.
    """
    remaining = [sequence for sequence in candidates if sequence]
    generated: list[int] = []

    while remaining:
        next_ids = list({
            sequence[len(generated)]
            for sequence in remaining
            if len(sequence) > len(generated)
        })
        if not next_ids:
            break

        logits = model.get_logits_from_input_ids(context + generated)
        token = best_allowed(logits, next_ids)
        generated.append(token)

        remaining = [
            sequence for sequence in remaining
            if sequence[:len(generated)] == generated
        ]
        if generated in remaining:
            return generated

    raise ValueError("The model could not select a permitted candidate.")


def generate_number(
    model: Any,
    context: list[int],
    token_sets: TokenSets,
    integer: bool = False,
) -> tuple[int | float, list[int]]:
    """Generate a numeric argument using restricted token IDs.

    Generation is limited to numeric tokens and stops when a delimiter
    is selected or the maximum number of tokens is reached.

    Args:
        model: Language model used to obtain the logits.
        context: Token IDs representing the current context.
        token_sets: Groups of available token IDs.
        integer: Whether the result must be an integer.

    Returns:
        A tuple containing the generated numeric value and its token IDs.

    Raises:
        ValueError: If the generated value is invalid or does not match
            the expected numeric type.
    """
    generated: list[int] = []

    for _ in range(MAX_NUMBER_TOKENS):
        logits = model.get_logits_from_input_ids(context + generated)
        allowed = token_sets.number_ids.copy()
        if generated:
            allowed.extend(token_sets.stop_ids)

        token = best_allowed(logits, allowed)
        if token in token_sets.stop_ids:
            break
        generated.append(token)

    text = model.decode(generated).strip()
    if not text or text in ("-", "."):
        raise ValueError("The model generated an invalid number.")

    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value: {text!r}") from exc

    if not np.isfinite(value):
        raise ValueError("The generated number is not finite.")

    if integer:
        if not value.is_integer():
            raise ValueError("INT expected")
        return int(value), generated

    return float(value), generated


def _quoted_values(prompt: str) -> list[str]:
    """Extract values enclosed in single or double quotes.

    Args:
        prompt: User's request.

    Returns:
        A list of extracted values without duplicates.
    """
    matches = re.findall(r'"([^"]*)"|\'([^\']*)\'', prompt)
    values = [double if double else single for double, single in matches]
    return list(dict.fromkeys(values))


def _word_values(prompt: str) -> list[str]:
    """Extract words and alphanumeric values from the request.

    Args:
        prompt: User's request.

    Returns:
        A list of extracted words without duplicates.
    """
    return list(dict.fromkeys(re.findall(r"[A-Za-z0-9_]+", prompt)))


def _string_candidates(prompt: str, parameter: str) -> list[str]:
    """Build possible string values based on the prompt and parameter.

    Args:
        prompt: User's request.
        parameter: Name of the function parameter.

    Returns:
        A list of possible string values without duplicates or empty strings.
    """
    quoted = _quoted_values(prompt)
    words = _word_values(prompt)

    if parameter == "source_string":
        candidates = quoted or words
    elif parameter == "regex":
        candidates = [r"\d+", "[aeiouAEIOU]", r"\w+", ".*"]
        for word in words:
            if len(word) > 1:
                candidates.extend(
                    (re.escape(word), r"\b" + re.escape(word) + r"\b"))
    elif parameter == "replacement":
        candidates = quoted + words
        if re.search(r"\basterisks?\b", prompt, flags=re.IGNORECASE):
            candidates.append("*")
    else:
        candidates = quoted + words

    return list(dict.fromkeys(value for value in candidates if value != ""))


def generate_string(
    model: Any,
    context: list[int],
    prompt: str,
    parameter: str,
    token_sets: TokenSets,
) -> tuple[str, list[int]]:
    """Select a string candidate instead of generating free-form text.

    Args:
        model: Language model used to obtain the logits.
        context: Token IDs representing the current context.
        prompt: User's request.
        parameter: Name of the function parameter.
        token_sets: Groups of available token IDs.

    Returns:
        A tuple containing the selected string and its token IDs.

    Raises:
        ValueError: If no valid string candidate or quote token is available.
    """
    if not token_sets.quote_ids:
        raise ValueError(
            'The vocabulary has no standalone'
            'double-quote token.'
        )

    values = _string_candidates(prompt, parameter)
    if not values:
        raise ValueError(
            f"No candidate text"
            f"found for parameter {parameter!r}."
        )

    quote_ids = encode_ids(model, '"')
    if not quote_ids:
        raise ValueError("The tokenizer could not encode a closing quote.")

    sequences = [encode_ids(model, value) + quote_ids for value in values]
    selected = select_sequence(model, context, sequences)

    for value, sequence in zip(values, sequences):
        if selected == sequence:
            return value, selected

    raise ValueError("Selected string did not match a candidate.")


def generate_boolean(
    model: Any,
    context: list[int],
) -> tuple[bool, list[int]]:
    """Select a boolean value using constrained decoding.

    The model chooses between the two available values: true and false.

    Args:
        model: Language model used to obtain the logits.
        context: Token IDs representing the current context.

    Returns:
        A tuple containing the selected boolean value and its token IDs.

    Raises:
        ValueError: If the selected value is not a valid boolean.
    """
    options = [encode_ids(model, "true"), encode_ids(model, "false")]
    selected = select_sequence(model, context, options)
    decoded = model.decode(selected).strip()

    if decoded not in ("true", "false"):
        raise ValueError("The model generated an invalid boolean.")

    return decoded == "true", selected


def build_context(functions: list[Function], prompt: str) -> str:
    """Build the context containing the available functions and user request.

    Each function is described with its name, parameters, types and
    description. The user's request is then added to the context.

    Args:
        functions: List of available functions.
        prompt: User's request.

    Returns:
        A string containing the complete context for the model.
    """
    descriptions: list[str] = []

    for function in functions:
        parameters = ", ".join(
            f"{name}: {details.type}"
            for name, details in function.parameters.items()
        )
        descriptions.append(
            f"{function.name}({parameters}): {function.description}"
        )

    return (
        "Choose the best function for the user's request.\n"
        "Extract argument values only. Do not execute the function.\n"
        + "\n".join(descriptions)
        + f"\nUser request: {prompt}\n"
        + "Select the function name:\n"
    )


def resolve_prompt(
    model: Any,
    vocab: dict[str, int],
    token_sets: TokenSets,
    functions: list[Function],
    prompt: str,
) -> FunctionCallResult:
    """Select the best function and extract its typed arguments.

    First, the model selects the function that best matches the user's
    request. Then, each argument is generated according to its declared
    type. The function itself is not executed.

    Args:
        model: Language model used for function and argument selection.
        vocab: Model vocabulary mapping tokens to their IDs.
        token_sets: Groups of available token IDs.
        functions: List of available function definitions.
        prompt: User's request.

    Returns:
        A FunctionCallResult containing the original prompt, selected
        function name and extracted arguments.

    Raises:
        ValueError: If the prompt is empty, the selected function is
            invalid or an argument type is not supported.
    """
    del vocab

    if not prompt.strip():
        raise ValueError("The prompt cannot be empty.")

    context = encode_ids(model, build_context(functions, prompt))
    function_sequences = [encode_ids(model, item.name) for item in functions]
    selected_function = select_sequence(model, context, function_sequences)
    function_name = model.decode(selected_function).strip()

    function = next(
        (item for item in functions if item.name == function_name),
        None,
    )
    if function is None:
        raise ValueError("Unknown function selected.")

    context += selected_function
    context += encode_ids(model, '\n{"')
    arguments: dict[str, Any] = {}

    for index, (name, details) in enumerate(function.parameters.items()):
        value: str | float | int | bool
        generated: list[int]

        if index:
            context += encode_ids(model, ',"')
        context += encode_ids(model, name + '":')

        if details.type == "string":
            context += encode_ids(model, '"')
            value, generated = generate_string(
                model, context, prompt, name, token_sets
            )
        elif details.type in ("number", "integer"):
            value, generated = generate_number(
                model,
                context,
                token_sets,
                integer=details.type == "integer",
            )
        elif details.type == "boolean":
            value, generated = generate_boolean(model, context)
        else:
            raise ValueError(
                f"Unsupported parameter type {details.type!r} for {name!r}."
            )

        arguments[name] = value
        context += generated

    return FunctionCallResult(
        prompt=prompt,
        name=function.name,
        parameters=arguments,
    )
