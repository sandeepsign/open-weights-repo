from dataclasses import dataclass
from datetime import date


@dataclass
class Expense:
    description: str
    amount_cents: int
    spent_on: date
    category: str = "general"
