"""Session draft state survives widget cleanup without crossing user sessions."""

from src.resume_draft import (clear_draft, current_draft, empty_draft, import_fields,
                              merge_matching_profile, restore_widgets, save_widgets)


def test_draft_survives_widget_cleanup_and_keeps_edits():
    state = {}
    restore_widgets(state)
    import_fields(state, {"name": "Alex Chen", "email": "alex@example.com",
                          "summary": "Original summary", "skills": "Python"})
    state["studio_summary"] = "Edited summary"
    state["studio_template"] = "Editorial Modern"
    save_widgets(state)
    for key in list(state):
        if key.startswith("studio_"):
            del state[key]
    restore_widgets(state)
    assert state["studio_name"] == "Alex Chen"
    assert state["studio_email"] == "alex@example.com"
    assert state["studio_summary"] == "Edited summary"
    assert state["studio_template"] == "Editorial Modern"
    merge_matching_profile(state, {"summary": "Old", "skills": "SQL",
                                   "education": "MS Data Science"})
    assert current_draft(state)["skills"] == "Python"
    assert current_draft(state)["education"] == "MS Data Science"
    clear_draft(state)
    assert current_draft(state) == empty_draft()
    assert state["studio_name"] == ""


def test_drafts_are_isolated_per_session():
    first, second = {}, {}
    import_fields(first, {"name": "Alex Chen", "email": "alex@example.com"})
    assert current_draft(second) == empty_draft()
    assert current_draft(first)["name"] == "Alex Chen"
    assert current_draft(second)["email"] == ""
