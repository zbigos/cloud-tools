# web

The dashboard and the JSON API: plain HTML with forms, served by Python's own web server,
and one small script that keeps the pages up to date.

A request goes through `guard.py`, which refuses other sites, to `handler.py`. A GET builds the data
in `state_view.py` and turns it into a page in `pages.py`. A POST to `/action/<name>` calls one
method of `OrchestratorApp` and redirects back to `/`.

Open pages follow along without reloading. `live.py` sends an event on `/api/events` after every
commit to the database, whoever made it. `templates/live.js` then fetches the page again and changes
only what is different. Anything that isn't in the database shows up with the next event, after 10
seconds at most.

| File | What it does |
|---|---|
| `handler.py` | All routes and form actions, and the thread that ticks the scheduler |
| `guard.py` | Who may talk to the server, and where a chat subscriber may write |
| `state_view.py` | The data behind the dashboard, also served as `/api/state` |
| `pages.py` | Fills the templates for each page |
| `formatting.py` | Times, money and progress as text, and HTML escaping |
| `live.py` | The event stream that tells pages to update |
| `render.py` | Replaces the placeholders in a template |

The HTML is in [`templates/`](templates/README.md).

## Before you change something

- **There is no login.** Whoever can send a request controls the daemon, so every request must go
  through `GuardedHandler`. See [docs/security.md](../../../../docs/security.md#the-web-ui).
- **Escape everything.** Job names, errors and agents' replies are untrusted, and `render()` escapes
  nothing. Use `_esc()` on each value that isn't a rendered template.
- **Only elements marked `data-live` are updated**, and each needs an `id` that is unique on its page.
  Keep forms that people type into outside of them, and give every table row a `data-key`: it keeps
  a button with its own job while rows come and go.
- A new form action needs a branch in `_dispatch`. Raise `ValueError` for bad input: the user then
  sees an error page.

Tests: `test_dashboard.py`, `test_archive.py`, `test_job_page.py`, `test_web_guard.py`,
`test_money_view.py`, `test_live_pages.py` (partly in Chrome, if there is one).
