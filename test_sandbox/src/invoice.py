"""Simple invoice pricing engine used as a separate test sandbox for Mini SWE Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LineItem:
    name: str
    unit_price: float
    quantity: int = 1


def calculate_subtotal(items: Sequence[LineItem]) -> float:
    """Return the sum of unit_price * quantity for all line items."""
    total = 0.0
    for item in items:
        if item.unit_price < 0:
            raise ValueError(f"Negative unit_price for '{item.name}'")
        if item.quantity < 0:
            raise ValueError(f"Negative quantity for '{item.name}'")
        total += item.unit_price * item.quantity
    return round(total, 2)


def calculate_total(
    items: Sequence[LineItem],
    discount_pct: float = 0.0,
    tax_rate: float = 0.0,
) -> float:
    """Compute final invoice total with percentage discount (0-100) and tax rate (0.0-1.0).

    Note: Intentional sandbox bug for testing bugfix workflows:
    tax is currently computed on the pre-discount subtotal instead of the discounted subtotal.
    """
    if not 0.0 <= discount_pct <= 100.0:
        raise ValueError("discount_pct must be between 0 and 100")
    if tax_rate < 0.0:
        raise ValueError("tax_rate cannot be negative")

    subtotal = calculate_subtotal(items)
    discount_amount = subtotal * (discount_pct / 100.0)
    discounted = subtotal - discount_amount
    tax_amount = subtotal * tax_rate  # BUG: should be discounted * tax_rate
    return round(discounted + tax_amount, 2)
