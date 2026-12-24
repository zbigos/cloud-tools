# scripts

Checks on the repository itself. `make check` and CI run them.

| File | What it does |
|---|---|
| `check_file_size.py` | Fails on a file over 350 lines and lists those over 250. Counts `.py`, `.sh`, `.html` and `.md` files (`make size`) |
| `check_readmes.py` | Fails if a folder with code has no README, or its README doesn't mention one of the files (`make readmes`) |

Added a module and `make readmes` complains? Add a line to the table in that folder's
README that says what the module is for.
