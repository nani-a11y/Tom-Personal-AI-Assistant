"""Update accumulated GitHub clone traffic statistics and shields.io badge."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def update_clone_stats(
    traffic: dict[str, Any],
    data_path: Path,
    badge_path: Path,
    *,
    now: datetime | None = None,
) -> int:
    """Merge GitHub traffic clones into accumulated stats and update badge JSON.

    Args:
        traffic: Parsed JSON payload from ``GET /repos/{owner}/{repo}/traffic/clones``.
        data_path: Path to ``clone-data.json``.
        badge_path: Path to ``badge.json``.
        now: Optional UTC timestamp override for deterministic testing.

    Returns:
        Updated cumulative total clones count.
    """
    if data_path.exists():
        accumulated = json.loads(data_path.read_text(encoding="utf-8"))
    else:
        accumulated = {}

    daily: dict[str, int] = dict(accumulated.get("daily", {}))

    for entry in traffic.get("clones", []):
        timestamp = entry.get("timestamp", "")
        if len(timestamp) < 10:
            continue
        date_key = timestamp[:10]
        daily[date_key] = int(entry.get("count", 0))

    total = sum(daily.values())
    ts = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")

    accumulated["daily"] = dict(sorted(daily.items()))
    accumulated["total_clones"] = total
    accumulated["last_updated"] = ts

    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(json.dumps(accumulated, indent=2) + "\n", encoding="utf-8")

    badge = {
        "schemaVersion": 1,
        "label": "Git Clones",
        "message": f"{total:,}",
        "color": "green",
        "namedLogo": "git",
    }
    badge_path.parent.mkdir(parents=True, exist_ok=True)
    badge_path.write_text(json.dumps(badge, indent=2) + "\n", encoding="utf-8")

    return total


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for updating clone stats from a traffic JSON file."""
    args = sys.argv[1:] if argv is None else argv
    traffic_path = Path(args[0]) if args else Path("/tmp/traffic.json")
    stats_dir = Path(".github/clone-stats")
    traffic = json.loads(traffic_path.read_text(encoding="utf-8"))
    total = update_clone_stats(
        traffic,
        stats_dir / "clone-data.json",
        stats_dir / "badge.json",
    )
    data = json.loads((stats_dir / "clone-data.json").read_text(encoding="utf-8"))
    print(f"Updated: {total:,} total clones across {len(data['daily'])} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
