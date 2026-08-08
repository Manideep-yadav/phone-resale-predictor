"""
Generates a realistic synthetic dataset of second-hand smartphone listings.

Why synthetic? Real scraped OLX/Cashify data isn't reachable from this
environment. This script encodes real-world depreciation patterns (steep
first-year drop, brand premium, condition multiplier) so the pipeline you
build on it transfers directly to a real scraped/Kaggle dataset later —
just keep the same column names.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

N = 6000

BRANDS = {
    # brand: (premium_multiplier, resale_retention_bonus)
    "Apple": (1.9, 0.10),
    "Samsung": (1.3, 0.03),
    "OnePlus": (1.1, 0.0),
    "Xiaomi": (0.85, -0.05),
    "Realme": (0.75, -0.08),
    "Vivo": (0.8, -0.05),
    "Oppo": (0.8, -0.05),
    "Nothing": (1.0, 0.0),
}

TIERS = ["Budget", "Mid-range", "Flagship"]
CONDITIONS = ["Excellent", "Good", "Fair", "Poor"]
CONDITION_MULT = {"Excellent": 0.95, "Good": 0.85, "Fair": 0.70, "Poor": 0.50}

rows = []
for _ in range(N):
    brand = np.random.choice(list(BRANDS.keys()))
    premium, retention_bonus = BRANDS[brand]

    tier = np.random.choice(TIERS, p=[0.4, 0.4, 0.2])
    tier_base_price = {"Budget": 12000, "Mid-range": 28000, "Flagship": 65000}[tier]

    ram_gb = np.random.choice([4, 6, 8, 12, 16], p=[0.15, 0.25, 0.3, 0.2, 0.1])
    storage_gb = np.random.choice([64, 128, 256, 512], p=[0.2, 0.4, 0.3, 0.1])
    battery_mah = int(np.random.normal(4800, 500))
    screen_size = round(np.random.normal(6.5, 0.3), 1)
    has_5g = np.random.choice([0, 1], p=[0.3, 0.7])

    months_since_release = np.random.randint(1, 48)
    original_price = int(
        tier_base_price * premium * (1 + 0.05 * (ram_gb / 8)) * (1 + 0.03 * (storage_gb / 128))
    )

    # Depreciation: steep in year 1, slows down after
    if months_since_release <= 12:
        depreciation = 1 - (0.35 + retention_bonus) * (months_since_release / 12)
    else:
        year1_value = 1 - (0.35 + retention_bonus)
        extra_months = months_since_release - 12
        depreciation = year1_value * (1 - 0.015 * extra_months)
    depreciation = max(depreciation, 0.15)

    condition = np.random.choice(CONDITIONS, p=[0.3, 0.4, 0.2, 0.1])
    warranty_months_left = max(0, np.random.randint(-6, 18))

    noise = np.random.normal(1.0, 0.05)

    resale_price = (
        original_price
        * depreciation
        * CONDITION_MULT[condition]
        * (1 + 0.02 * min(warranty_months_left, 12))
        * noise
    )
    resale_price = max(int(resale_price), 1500)

    rows.append(
        {
            "brand": brand,
            "tier": tier,
            "ram_gb": ram_gb,
            "storage_gb": storage_gb,
            "battery_mah": battery_mah,
            "screen_size": screen_size,
            "has_5g": has_5g,
            "months_since_release": months_since_release,
            "original_price": original_price,
            "condition": condition,
            "warranty_months_left": warranty_months_left,
            "resale_price": resale_price,
        }
    )

df = pd.DataFrame(rows)
df.to_csv("data/phone_resale_data.csv", index=False)
print(f"Generated {len(df)} rows -> data/phone_resale_data.csv")
print(df.head())
