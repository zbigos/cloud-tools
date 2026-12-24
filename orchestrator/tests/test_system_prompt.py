"""The built-in system prompt lists the tools a job has."""

from __future__ import annotations


from orchestrator.agent.prompt_builder import build_system_prompt


def test_default_prompt_documents_spawn_ml_job() -> None:
    assert "spawn_ml_job" in build_system_prompt()
    assert "children/<job_id>" in build_system_prompt()


def test_build_system_prompt_filters_tools() -> None:
    text = build_system_prompt(("read_file", "write_file"))
    assert "read_file" in text and "write_file" in text
    assert "exec" not in text and "spawn_ml_job" not in text and "crop" not in text
    # Aliases resolve to canonical names.
    text = build_system_prompt(("cpu_job",))
    assert "spawn_cpu_job" in text
    # Attachment cap renumbers the pool docs.
    text = build_system_prompt(("read_image",), max_trajectory_attachments=4)
    assert "4-slot" in text and "1-4" in text and "a 5th image" in text
