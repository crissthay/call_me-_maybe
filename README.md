*This project was created as part of the 42 curriculum by tmontezu.*

# Call-me-maybe

## Description

Call Me Maybe is a project where, in simple terms, we create something similar to an AI parser.

We use an LLM provided by the subject itself. The project gives us two JSON files: one containing prompts and another containing the available functions.

When the program runs, it must analyse each prompt and choose the function that best matches the user's request.

The program should not execute the function or provide the actual answer. Its only job is to identify the function that best matches the user's request and extract the required arguments.

## Instructions

To get started, you only need to use the following commands:

- `make` – Installs all the project dependencies.
- `make run` – Runs the program. Alternatively, you can use `uv run python -m src`.
- `make clean` – Removes generated files and temporary data.

**Quick start**

```bash
make
make run
make clean
```

**Requirements**

- Python 3.10 or higher
- `uv` for dependency management

**Input files**

The project uses two JSON files as input:

- `functions_definition.json` – Contains the available functions, their descriptions and parameters.
- `function_calling_tests.json` – Contains the prompts that the program needs to analyse.

**Output**

The results are saved in:

`data/output/function_calls.json`

Each result contains the original prompt, the selected function and its extracted arguments.

**Custom inputs**

You can change the input prompts and function definitions by editing the corresponding JSON files.

## Algorithm explanation

**How it works**

The approach I used to solve this problem was based on tokenization. Each word or sentence is represented by tokens, which are converted into numerical IDs.

Using the LLM, I obtain the logits for the possible function names. The model uses these scores to select the function that best matches the user's request.

After selecting the function, the program moves on to extracting its arguments. Depending on the parameter type, it uses constrained decoding to select valid values, such as strings, numbers or booleans.

The final result contains the original prompt, the selected function and its arguments in JSON format. The function itself is never executed.

**Tokenization**

For tokenization, I use `load_vocab()`, which loads a dictionary that maps each token to a numerical ID. Then, using `encode_ids()`, I can convert the prompts and function names into sequences of IDs that the model can process.

**Algorithm explanation**

The algorithm starts by receiving the user's prompt and the available functions. First, it builds a context containing the description of each function, its parameters and the user's request.

Then, it uses the LLM's logits to select the function that best matches the request from the available options. For this, I use `select_sequence()`, which compares the token sequences of the function names and selects one based on the model's logits.

After selecting the function, the program starts extracting the required arguments. Depending on the parameter type, it uses a different function:

- `generate_string()` for string arguments.
- `generate_number()` for numeric arguments.
- `generate_boolean()` for boolean arguments.

During this process, I use constrained decoding to limit which tokens can be selected. This means the model cannot choose just any token from the vocabulary, only the ones allowed at each step.

Finally, the arguments are stored together with the function name and the original prompt, creating the result in JSON format.

## Design decisions

One of the main decisions was to use constrained decoding to control the tokens selected by the model.

I also decided to separate argument generation according to their types. This way, each parameter type has its own logic, making the code more organised and easier to understand.

Another decision was to use the LLM's own logits to make the selections instead of creating fixed rules based on keywords. This allows the selection to depend on the context of the request and the available functions.

## Performance analysis

The accuracy depends greatly on how the user writes the prompt and on the model's ability to understand the request.

Using constrained decoding helps keep the results within the allowed options and ensures that the arguments follow their expected types.

In terms of speed, the program needs to request the model's logits several times, especially when generating sequences containing multiple tokens. This can make the process slower, depending on the prompt length and the number of available functions.

Despite these restrictions, the program can still select a function or an argument that does not exactly match the user's intention. Therefore, a valid output format does not necessarily mean that the result is semantically correct.

## Challenges faced

One of the biggest challenges was understanding how logits work and how to use them to select the most suitable tokens.

Another difficulty was implementing constrained decoding, since it was necessary to limit the available options without preventing the model from making context-based decisions.

Working with different argument types was also challenging, as strings, numbers and booleans require different approaches.

Finally, it was necessary to handle situations where the prompt is unclear or does not contain enough information to extract the required arguments.

## Testing strategy

To test the program, I used different prompts and checked whether the selected function and extracted arguments matched the user's request.

I also tested shorter requests, informal prompts and less clear instructions to understand how the model behaved in different situations.

Additionally, I checked whether the returned arguments matched the types defined in the function definitions and whether the final result was produced in the expected JSON format.

## Resources

https://youtu.be/6E-0aLxMRl4?si=vYAPZm-
https://youtu.be/nKSk_TiR8YA?si=OlZAOCdwpZcVXXWS
https://youtu.be/dqTZCknuctk?si=4HzP_j4AxaDt_xdV
https://youtu.be/pySn79FoChE?si=4fv7lJSb4w8dO6z8


AI used for translation and linguistic correction of README files and docstrings, as well as for help and documentation regarding LLMs.