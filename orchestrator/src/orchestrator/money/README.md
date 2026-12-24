# money

Keeps the CPU pods an agent starts inside its budget. What that means for a user is in
[the user guide](../../../README.md#money).

One rule holds at any moment, for each budget, also if the daemon dies right now:

> spent so far + (rate × time until the deadline the provider holds), summed over the pods,
> is at most the budget

It works because the provider stops a pod at its deadline without our help. So the only thing to
get right is which deadlines are sent, and in which order:

1. `pools.py` finds the budget: the topmost agent holds it for all its descendants.
2. `budget.py` divides what is left into equal time for all pods. This is only arithmetic and
   costs no provider calls.
3. `deadlines.py` compares that with the deadlines the provider holds. An **earlier** one is sent,
   and confirmed, before a new pod gets the money. A **later** one is sent only when a pod comes
   close to its current one: 15 minutes, or a quarter of its last extension.
4. `ledger.py` records all of it before it happens.

| File | What it does |
|---|---|
| `budget.py` | How long each pod may run on the money left. No I/O, no clock |
| `deadlines.py` | Whether a new pod may start, and moving deadlines |
| `ledger.py` | Table `cpu_runs`: what each job's pod cost and until when it can still cost money |
| `pools.py` | Whose budget a job uses, how it stands, and what agents and the UI are told |

## Before you change something

- `stop_at` in the ledger must never be earlier than the deadline the provider really has. While a
  change is under way, `stop_known` is false.
- A pod counts until it is confirmed gone. A failed call never frees money.
- Count provider calls. `test_deadlines.py` runs on a simulated cloud
  ([`sim_cloud.py`](../../../tests/README.md)) that checks the rule after every call and every step
  of time, and some tests limit how many calls are made.

Tests: `test_budget.py`, `test_deadlines.py`, `test_money_view.py`.
