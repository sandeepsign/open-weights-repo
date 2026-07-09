from datetime import date

from expense_tracker.models import Expense
from expense_tracker.report import expenses_for_month, monthly_total_dollars


SAMPLE = [
    Expense("rent", 185000, date(2026, 6, 1)),          # first day of month — must be included
    Expense("coffee", 475, date(2026, 6, 14)),
    Expense("coffee", 475, date(2026, 6, 21)),
    Expense("groceries", 12349, date(2026, 6, 30)),
    Expense("july rent", 185000, date(2026, 7, 1)),     # next month — must be excluded
]


def test_month_boundaries():
    june = expenses_for_month(SAMPLE, 2026, 6)
    descriptions = sorted(e.description for e in june)
    assert descriptions == ["coffee", "coffee", "groceries", "rent"]


def test_monthly_total_is_exact():
    # 1850.00 + 4.75 + 4.75 + 123.49 = 1982.99
    assert monthly_total_dollars(SAMPLE, 2026, 6) == 1982.99
