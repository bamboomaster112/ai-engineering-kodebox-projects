"""Check that AI Desk's spans reach Phoenix: list projects and count recent spans by name and kind.

    ~/phoenix/venv/bin/python setup/phoenix_check.py [project]
"""

from __future__ import annotations

import sys
from collections import Counter

from phoenix.client import Client

BASES = ("http://127.0.0.1:6006/phoenix", "http://127.0.0.1:6006")


def connect() -> tuple[Client, str]:
    last = ""
    for base in BASES:
        try:
            client = Client(base_url=base)
            client.projects.list()
            return client, base
        except Exception as err:  # noqa: BLE001 - try the next base URL
            last = f"{base}: {str(err)[:120]}"
    raise SystemExit(f"Phoenix is not reachable ({last})")


def main() -> None:
    client, base = connect()
    projects = [p["name"] for p in client.projects.list()]
    print(f"Phoenix at {base}; projects: {projects}")
    project = sys.argv[1] if len(sys.argv) > 1 else "aidesk-kodekey"
    if project not in projects:
        print(f"no project {project!r} yet")
        return
    df = client.spans.get_spans_dataframe(project_identifier=project, limit=500)
    kinds = Counter(zip(df["name"], df["span_kind"], strict=True))
    print(f"{len(df)} recent spans in {project}:")
    for (name, kind), n in sorted(kinds.items()):
        print(f"  {n:>4}  {kind:<10} {name}")
    llm = df[df["span_kind"] == "LLM"]
    if len(llm) and "attributes.llm.token_count.total" in llm:
        print(f"LLM spans with token counts: {llm['attributes.llm.token_count.total'].notna().sum()} of {len(llm)}")


if __name__ == "__main__":
    main()
