from collections.abc import Mapping, Sequence

MAX_HISTORY_MESSAGES = 4
MAX_HISTORY_CHARS = 4000
_TRUNCATION_MARKER = "[truncated] "


def format_recent_history(messages: Sequence[Mapping[str, object]]) -> str:
    """Format a bounded history, excluding the current user message."""
    recent_messages = messages[:-1][-MAX_HISTORY_MESSAGES:]
    selected_lines: list[str] = []
    used_chars = 0

    for message in reversed(recent_messages):
        role = "User" if message.get("role") == "user" else "Assistant"
        prefix = f"{role}: "
        raw_content = message.get("content", "")
        content = raw_content if isinstance(raw_content, str) else str(raw_content)
        separator_chars = 1 if selected_lines else 0
        available_chars = MAX_HISTORY_CHARS - used_chars - separator_chars

        if available_chars <= len(prefix):
            break

        if len(prefix) + len(content) > available_chars:
            content_chars = available_chars - len(prefix) - len(_TRUNCATION_MARKER)
            if content_chars <= 0:
                break
            line = f"{prefix}{_TRUNCATION_MARKER}{content[:content_chars]}"
        else:
            line = f"{prefix}{content}"

        selected_lines.append(line)
        used_chars += len(line) + separator_chars

        if len(prefix) + len(content) > available_chars:
            break

    return "\n".join(reversed(selected_lines))
