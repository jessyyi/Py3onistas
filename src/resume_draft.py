"""Per-session resume draft independent of Streamlit widget lifecycle."""

FIELDS = ("name", "email", "phone", "location", "links", "summary",
          "education", "experience", "projects", "skills", "additional")
DEFAULT_TEMPLATE = "Technical Classic"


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
    return draft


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
                "resume_matching_upload", "resume_matching_paste",
                "jobscope_matching_profile",
                "resume_matching_fingerprint", "resume_matching_skills",
                "resume_matching_education", "resume_matching_experience"):
        state.pop(key, None)
