"""Load the named PostgreSQL statements shipped with busi-messaging."""

import re
from importlib.resources import files


class QueryResolver:
    """Resolve named statements from the packaged SQL file."""

    def __init__(self) -> None:
        source = files(__package__).joinpath("queries.sql").read_text(encoding="utf-8")
        sections = re.split(r"^-- name: (\w+)\n", source, flags=re.MULTILINE)
        self._queries = {
            name: statement.strip()
            for name, statement in zip(sections[1::2], sections[2::2], strict=True)
        }

    def resolve(self, name: str) -> str:
        """Return the SQL statement or raise KeyError for an unknown name."""
        return self._queries[name]


query_resolver = QueryResolver()
