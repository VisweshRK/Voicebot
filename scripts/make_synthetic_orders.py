"""Generate deterministic demo orders. All names, locations and phones are placeholders."""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["order_id", "customer_id", "phone", "product_id", "product_name", "price", "order_date",
          "status", "courier", "tracking_id", "expected_delivery_date", "delivery_location", "customer_name"]
ACTIVE = ["confirmed", "packed", "shipped", "out_for_delivery"]


def make_orders():
    with (ROOT / "data/synthetic_furniture_catalogue.csv").open(encoding="utf-8-sig", newline="") as source:
        products = list(csv.DictReader(source))
    rng = random.Random(42)
    rows = []
    # Customer 01 has no orders, 02 has one active, 03 has three active,
    # 04 has delivered only, 05 has cancelled and returned only.
    groups = {2: ["shipped"], 3: ["confirmed", "packed", "out_for_delivery"],
              4: ["delivered", "delivered"], 5: ["cancelled", "returned"],
              6: ["confirmed", "shipped"]}
    for customer in range(7, 58):
        groups[customer] = [rng.choice(ACTIVE + ["delivered", "cancelled", "returned"])]
    for customer, statuses in groups.items():
        for status in statuses:
            product = rng.choice(products)
            index = len(rows) + 1
            ordered = date(2026, 11, 1) + timedelta(days=index % 25)
            # Some shipped orders have a past estimate to represent a delay.
            estimate = ordered + timedelta(days=2 if index % 5 == 0 else 12)
            rows.append(dict(zip(FIELDS, [f"DEMO-ORD-{index:04}", f"DEMO-CUS-{customer:02}",
                f"90000000{customer:02}", product["product_id"], product["product_name"], product["price_inr"],
                ordered.isoformat(), status, "Demo Courier", f"DEMO-TRK-{index:04}", estimate.isoformat(),
                "Synthetic demo location", f"Demo Customer {customer:02}"])))
    return rows


def main():
    path = ROOT / "data/synthetic_orders.csv"
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(make_orders())
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
