"""Monthly reporting for the expense tracker.

NOTE: this module contains the planted bugs for the hack-session demo.
"""
from collections import defaultdict
from datetime import date

from .models import Expense


def expenses_for_month(expenses: list[Expense], year: int, month: int) -> list[Expense]:
    """Return the expenses that fall inside the given calendar month."""
    start = date(year, month, 1)
    # Half-open interval [start, end): includes the first day of the month
    # and excludes the first day of the next month.
    if month == 12:
        end = date(year + 1, 1, 1)
    else:
        end = date(year, month + 1, 1)
    return [e for e in expenses if start <= e.spent_on < end]


def monthly_total_dollars(expenses: list[Expense], year: int, month: int) -> float:
    """Total spend for a month, in dollars."""
    selected = expenses_for_month(expenses, year, month)
    # Sum in cents (exact integer arithmetic) and convert to dollars once,
    # so cents are never lost to intermediate rounding.
    total_cents = sum(e.amount_cents for e in selected)
    return total_cents / 100


def category_breakdown(expenses: list[Expense], year: int, month: int) -> dict[str, float]:
    """Dollar totals per category for a month."""
    selected = expenses_for_month(expenses, year, month)
    buckets: dict[str, int] = defaultdict(int)
    for e in selected:
        buckets[e.category] += e.amount_cents
    return {cat: cents / 100 for cat, cents in buckets.items()}
