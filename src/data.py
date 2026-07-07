import math
import random


def generate_business_series(n_samples, seed):
    rng = random.Random(seed)
    rows = []
    y_values = []

    for t in range(n_samples):
        price_index = 1.0 + 0.10 * math.sin(2 * math.pi * (t + 5) / 52)
        competitor_pressure = 0.5 + 0.5 * math.sin(2 * math.pi * (t + 11) / 37)
        campaign = 1 if t % 58 in (0, 1, 2, 3) or t % 91 in (8, 9) else 0
        holiday = 1 if t % 90 in range(12, 18) else 0
        stock_risk = 1 if competitor_pressure > 0.86 and t > 150 else 0
        regime = 1 if t >= int(n_samples * 0.58) else 0

        trend = 82 + 0.006 * t
        monthly = 13.5 * math.sin(2 * math.pi * t / 30)
        weekly = 5.0 * math.cos(2 * math.pi * t / 7)
        external = -10.0 * (price_index - 1.0) - 4.0 * competitor_pressure
        events = 20.0 * campaign + 9.0 * holiday - 13.0 * stock_risk
        interaction = campaign * (8.0 + 20.0 * max(0.0, math.sin(2 * math.pi * t / 30)))
        nonlinear_price = -95.0 * max(price_index - 1.035, 0) ** 2 * 100
        competition_gate = -17.0 * stock_risk * max(0.0, math.sin(2 * math.pi * t / 30))
        regime_effect = regime * 4.0
        memory = 0.05 * y_values[-1] if y_values else 0.0
        noise = rng.gauss(0, 2.2)

        demand = (
            trend
            + monthly
            + weekly
            + external
            + events
            + interaction
            + nonlinear_price
            + competition_gate
            + regime_effect
            + memory
            + noise
        )
        y_values.append(demand)
        rows.append(
            {
                "t": t,
                "price_index": price_index,
                "competitor_pressure": competitor_pressure,
                "campaign": campaign,
                "holiday": holiday,
                "stock_risk": stock_risk,
                "regime": regime,
                "demand": demand,
            }
        )

    return rows
