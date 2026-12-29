# system_prompts

The built-in system prompts other than "a", kept next to it so that two wordings can be compared
on real jobs. A job picks one with `MLJobSpec.prompt_variant`.

Variant "a" is not here. Its text is in [`prompt_builder.py`](../prompt_builder.py), with the
tool docs in [`tools/registry.py`](../tools/registry.py).

| File | What it does |
|---|---|
| `b.md` | Variant "b": the text around the tools. `{tools}` marks where their docs go |
| `b_tools.md` | Variant "b": one `## <tool name>` section per tool |

`__init__.py` puts the two together, with only the tools the job may use. `{pool}` in either file
becomes the number of images the job may have in view.

## Before you change something

- To try another wording, add a variant instead of editing one that is being compared: two new
  files here, a stage prompt set in `cookbook/prompts/<variant>/`, and the name in
  `PROMPT_VARIANTS` in `ml.py`.
- Files are loaded by exact name, `<variant>.md` and `<variant>_tools.md`. Nothing reads the whole
  folder, so this README is never part of a prompt.
- The examples have to work: `test_prompt_examples.py` tries JSON from the prompts on the code
  that has to accept it, and `test_prompt_variants.py` checks that every tool has a section.
- How to run a comparison is in the [cookbook README](../../cookbook/README.md).
