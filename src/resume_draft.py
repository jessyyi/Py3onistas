"""Per-session resume draft independent of Streamlit widget lifecycle."""

FIELDS = ("name", "email", "phone", "location", "links", "summary",
          "education", "experience", "projects", "skills", "additional")
DEFAULT_TEMPLATE = "Technical Classic"
REVISION_HISTORY = "jobscope_resume_revision_history"
DISMISSED_REVISIONS = "jobscope_resume_dismissed_revisions"


def empty_draft():
    """Create an isolated draft with all editable fields."""
    return {**{field: "" for field in FIELDS}, "template": DEFAULT_TEMPLATE,
            "section_order": [], "section_blocks": [], "original_fields": {}}


def current_draft(state):
    """Return the session's draft, creating it only for this session."""
    if "jobscope_resume_draft" not in state:
        state["jobscope_resume_draft"] = empty_draft()
    return state["jobscope_resume_draft"]


def restore_widgets(state):
    """Restore widgets after Streamlit removes inactive page widget keys."""
    draft = current_draft(state)
    for field in (*FIELDS, "template"):
        state.setdefault(f"studio_{field}", draft[field])


def save_widgets(state):
    """Copy current editor values into the durable session draft."""
    draft = current_draft(state).copy()
    for field in (*FIELDS, "template"):
        key = f"studio_{field}"
        if key in state:
            draft[field] = state[key]
    state["jobscope_resume_draft"] = draft
    return draft


def import_fields(state, fields):
    """Replace the previous candidate completely after a new import."""
    draft = empty_draft()
    draft["template"] = current_draft(state)["template"]
    for field in FIELDS:
        draft[field] = fields.get(field, "")
        state[f"studio_{field}"] = draft[field]
    draft["section_order"] = list(fields.get("section_order", []))
    draft["section_blocks"] = list(fields.get("section_blocks", []))
    draft["original_fields"] = {field: draft[field] for field in FIELDS}
    state["jobscope_resume_draft"] = draft
    state.pop(REVISION_HISTORY, None)
    state.pop(DISMISSED_REVISIONS, None)
    return draft


def _live_field(state, field):
    """Prefer the widget value if a manual edit arrived with a button click."""
    return state.get(f"studio_{field}", current_draft(state)[field])


def accept_revision(state, revision):
    """Apply a proposal only to the exact draft shown in its preview."""
    if _live_field(state, revision.field) != revision.before:
        return
    state[f"studio_{revision.field}"] = revision.after
    save_widgets(state)
    state[REVISION_HISTORY] = (*state.get(REVISION_HISTORY, ()), revision)


def keep_original(state, revision):
    """Dismiss an exact proposal without touching the editor or its history."""
    if _live_field(state, revision.field) == revision.before:
        dismissed = state.get(DISMISSED_REVISIONS, frozenset())
        state[DISMISSED_REVISIONS] = dismissed | {revision.key}


def can_undo_revision(state):
    """Check that undo would preserve any newer manual changes."""
    history = state.get(REVISION_HISTORY, ())
    return bool(history and _live_field(state, history[-1].field) == history[-1].after)


def undo_revision(state):
    """Restore the preceding draft value when it has not since been edited."""
    if not can_undo_revision(state):
        return
    history = state[REVISION_HISTORY]
    revision = history[-1]
    state[f"studio_{revision.field}"] = revision.before
    save_widgets(state)
    state[REVISION_HISTORY] = history[:-1]


def merge_matching_profile(state, profile):
    """Fill only blank draft evidence from the matching page."""
    draft = current_draft(state).copy()
    for field in ("skills", "education", "experience"):
        if not draft[field] and profile.get(field):
            draft[field] = profile[field]
    state["jobscope_resume_draft"] = draft
    return draft


def clear_draft(state):
    """Remove personal draft and matching-transfer state in this session."""
    state["jobscope_resume_draft"] = empty_draft()
    for field in (*FIELDS, "template"):
        state[f"studio_{field}"] = state["jobscope_resume_draft"][field]
    for key in ("studio_upload", "studio_paste", "studio_matching_text",
                "studio_draft_ready", "jobscope_matching_transfer",
                "jobscope_resume_original", "jobscope_resume_target",
                "jobscope_resume_comparison", "jobscope_open_target_studio",
                REVISION_HISTORY, DISMISSED_REVISIONS,
                "resume_matching_upload", "resume_matching_paste",
                "jobscope_matching_profile",
                "resume_matching_fingerprint", "resume_matching_skills",
                "resume_matching_education", "resume_matching_experience"):
        state.pop(key, None)
