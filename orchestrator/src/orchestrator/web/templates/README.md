# templates

The HTML of the web UI. [`pages.py`](../README.md) fills these files in.

`{{ name }}` is replaced by a value. There are no loops or conditions: a table is made by filling a
row template once per row and putting the result into the page.

| Pages | |
|---|---|
| `dashboard.html` | `/` |
| `archive.html` | `/archive` |
| `ml_job.html` | `/job/<id>`, for an agent job |
| `notifications.html` | `/notifications` |
| `error.html` | Any error in a form or a wrong job id |
| `live.js` | Not a page: the script that keeps the others up to date. See [`../README.md`](../README.md) |

| Parts | |
|---|---|
| `job_row.html`, `finished_row.html`, `agent_row.html`, `child_row.html` | A job, in its different tables |
| `pod_row.html`, `external_pod_row.html` | A pod of the daemon, and any other pod `podctl` lists |
| `message_row.html`, `trace_row.html`, `report_row.html` | An agent's messages, turns and status reports |
| `notification_row.html`, `pending_row.html`, `subscriber_row.html` | A sent and an unsent notification, and a subscriber |
| `empty_row.html`, `note.html` | "Nothing here", and a remark above the tables |
| `cancel_form.html`, `terminate_form.html`, `retry_form.html`, `subscriber_action.html` | Buttons |
| `option.html`, `checkbox.html` | Choices in a form |

- Values are put in as they are. `pages.py` must escape them.
- A name that `pages.py` doesn't fill becomes an empty string, without an error. Look at the page
  after renaming one.
