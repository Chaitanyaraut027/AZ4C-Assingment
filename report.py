"""Print the TiffinRocket weekly complaint report for every week in data/reviews.csv."""
from __future__ import annotations

from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def print_all_weekly_reports() -> None:
    """Load reviews.csv and print the top 3 negative complaint themes per 7-day week."""
    rows = load_reviews()
    if not rows:
        print("No reviews found.")
        return

    first_day = min(date.fromisoformat(r["date"]) for r in rows)
    last_day = max(date.fromisoformat(r["date"]) for r in rows)

    week_num = 1
    cur = first_day
    while cur <= last_day:
        week_end = cur + timedelta(days=6)
        report = weekly_report(rows, cur.isoformat())
        print(f"\n=== Week {week_num}: {cur.isoformat()} to {week_end.isoformat()} ===")
        if not report:
            print("  No negative complaints recorded.")
        for rank, item in enumerate(report, start=1):
            print(f"  {rank}. {item['theme']} ({item['count']} reviews) — e.g. \"{item['example']}\"")
        cur += timedelta(days=7)
        week_num += 1


if __name__ == "__main__":
    print_all_weekly_reports()
