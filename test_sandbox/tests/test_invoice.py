"""Unit tests for the invoice sandbox package."""

import unittest

from src.invoice import LineItem, calculate_subtotal, calculate_total


class TestInvoice(unittest.TestCase):
    def test_subtotal_multiple_items(self) -> None:
        items = [
            LineItem("Keyboard", 50.0, 2),
            LineItem("Mouse", 25.0, 1),
        ]
        self.assertEqual(calculate_subtotal(items), 125.0)

    def test_subtotal_rejects_negative_price(self) -> None:
        with self.assertRaises(ValueError):
            calculate_subtotal([LineItem("Bad", -1.0, 1)])

    def test_total_without_discount_or_tax(self) -> None:
        items = [LineItem("Monitor", 200.0, 1)]
        self.assertEqual(calculate_total(items), 200.0)

    def test_total_with_discount_only(self) -> None:
        items = [LineItem("Monitor", 200.0, 1)]
        self.assertEqual(calculate_total(items, discount_pct=10.0), 180.0)

    def test_total_with_tax_only(self) -> None:
        items = [LineItem("Monitor", 200.0, 1)]
        self.assertEqual(calculate_total(items, tax_rate=0.1), 220.0)

    def test_invalid_discount_raises(self) -> None:
        items = [LineItem("Monitor", 200.0, 1)]
        with self.assertRaises(ValueError):
            calculate_total(items, discount_pct=150.0)


if __name__ == "__main__":
    unittest.main()
