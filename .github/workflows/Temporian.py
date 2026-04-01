"""
Temporian Feature Engineering — Financial Transactions
=======================================================
Demonstrates:
  - Rolling aggregations (sum, mean, std)
  - Last-N-events features (sum, mean, max, count)
  - Lag / moving window features
  - Calendar features (hour, day of week)

Requirements:
  pip install temporian
"""

import datetime
import numpy as np
import temporian as tp

# ─────────────────────────────────────────────
# 1. CREATE SAMPLE DATA
# ─────────────────────────────────────────────
# Simulate irregular transaction events for two customers

np.random.seed(42)

# Build timestamps spread over ~30 days (in seconds since epoch)
base = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)

def random_timestamps(n: int, days: int = 30) -> list[float]:
    deltas = np.sort(np.random.uniform(0, days * 86400, n))
    return [(base + datetime.timedelta(seconds=float(d))).timestamp() for d in deltas]

n_per_customer = 50

timestamps = random_timestamps(n_per_customer * 2)
customer_ids = (["alice"] * n_per_customer) + (["bob"] * n_per_customer)
amounts      = np.round(np.random.exponential(scale=120, size=n_per_customer * 2), 2)
is_foreign   = np.random.choice([0, 1], size=n_per_customer * 2, p=[0.85, 0.15]).astype(np.float64)

# Sort everything by timestamp
order = np.argsort(timestamps)
timestamps   = np.array(timestamps)[order]
customer_ids = np.array(customer_ids)[order]
amounts      = amounts[order]
is_foreign   = is_foreign[order]

# ─────────────────────────────────────────────
# 2. BUILD AN EVENTSET
# ─────────────────────────────────────────────
transactions = tp.event_set(
    timestamps=timestamps,
    features={
        "customer_id": customer_ids,
        "amount":      amounts,
        "is_foreign":  is_foreign,
    },
    indexes=["customer_id"],    # one time-line per customer
)

print("=== Raw EventSet ===")
print(transactions)

# ─────────────────────────────────────────────
# 3. ROLLING AGGREGATIONS
# ─────────────────────────────────────────────
# Use a node reference for chaining operators
node = transactions.node()

# 7-day rolling window (7 * 24 * 3600 seconds)
window_7d = tp.duration.days(7)

rolling_sum_7d  = tp.moving_sum(node["amount"],  window_length=window_7d)
rolling_mean_7d = tp.simple_moving_average(node["amount"],  window_length=window_7d)
rolling_std_7d  = tp.moving_standard_deviation(node["amount"], window_length=window_7d)
rolling_count_7d = tp.moving_count(node["amount"], window_length=window_7d)

# 30-day rolling window for slower-moving baselines
window_30d = tp.duration.days(30)
rolling_mean_30d = tp.simple_moving_average(node["amount"], window_length=window_30d)

# Foreign transaction rate over 7 days
foreign_rate_7d = tp.simple_moving_average(node["is_foreign"], window_length=window_7d)

print("\n=== Rolling sum (7d) ===")
print(tp.evaluate(rolling_sum_7d, {node: transactions}))

# ─────────────────────────────────────────────
# 4. LAST-N-EVENTS FEATURES
# ─────────────────────────────────────────────
# Temporian's windows are time-based, but we can do event-count-based
# windows using since_last(steps=N), which returns a variable window_length
# equal to the time elapsed since exactly N events ago.
# Passing that as window_length to any aggregation gives "last N events".

def last_n_window(evset_node, n: int):
    """Returns a variable window_length covering the last N events."""
    return evset_node.since_last(steps=n)

# Last 5 events
w5 = last_n_window(node, 5)
last5_sum   = tp.moving_sum(node["amount"],              window_length=w5)
last5_mean  = tp.simple_moving_average(node["amount"],   window_length=w5)
last5_max   = tp.moving_max(node["amount"],              window_length=w5)
last5_min   = tp.moving_min(node["amount"],              window_length=w5)
last5_std   = tp.moving_standard_deviation(node["amount"], window_length=w5)
last5_count = tp.moving_count(node["amount"],            window_length=w5)
last5_foreign_sum = tp.moving_sum(node["is_foreign"],    window_length=w5)

# Last 10 events (useful for slightly longer behaviour baseline)
w10 = last_n_window(node, 10)
last10_sum  = tp.moving_sum(node["amount"],              window_length=w10)
last10_mean = tp.simple_moving_average(node["amount"],   window_length=w10)
last10_max  = tp.moving_max(node["amount"],              window_length=w10)

# Last 3 events (very short-term velocity)
w3 = last_n_window(node, 3)
last3_sum   = tp.moving_sum(node["amount"],              window_length=w3)
last3_max   = tp.moving_max(node["amount"],              window_length=w3)

# NOTE: since_last() returns NaN until enough prior events exist
# (e.g. last5 features will be NaN for the first 4 events per customer).
# Filter or impute downstream as needed.

print("\n=== Last-5-events sum ===")
print(tp.evaluate(last5_sum, {node: transactions}))

# ─────────────────────────────────────────────
# 5. LAG / MOVING WINDOW FEATURES
# ─────────────────────────────────────────────
# Minimum / maximum seen in the last 3 days (time-based, useful for anomaly detection)
min_3d = tp.moving_min(node["amount"], window_length=tp.duration.days(3))
max_3d = tp.moving_max(node["amount"], window_length=tp.duration.days(3))

# Ratio of current amount to 7-day rolling mean (spike detector)
ratio_to_mean = node["amount"] / (rolling_mean_7d + 1e-6)  # avoid div-by-zero

print("\n=== Ratio of current amount to 7-day mean ===")
print(tp.evaluate(ratio_to_mean, {node: transactions}))

# ─────────────────────────────────────────────
# 6. CALENDAR FEATURES
# ─────────────────────────────────────────────
hour_of_day  = tp.calendar_hour(node)        # 0–23
day_of_week  = tp.calendar_day_of_week(node) # 0=Mon … 6=Sun
day_of_month = tp.calendar_day_of_month(node)
month        = tp.calendar_month(node)

print("\n=== Calendar: hour of day ===")
print(tp.evaluate(hour_of_day, {node: transactions}))

# ─────────────────────────────────────────────
# 7. COMBINE ALL FEATURES INTO ONE EVENTSET
# ─────────────────────────────────────────────
features = tp.glue(
    node["amount"],
    node["is_foreign"],
    # Time-based rolling features
    tp.rename(rolling_sum_7d,   "amount_sum_7d"),
    tp.rename(rolling_mean_7d,  "amount_mean_7d"),
    tp.rename(rolling_std_7d,   "amount_std_7d"),
    tp.rename(rolling_count_7d, "txn_count_7d"),
    tp.rename(rolling_mean_30d, "amount_mean_30d"),
    tp.rename(foreign_rate_7d,  "foreign_rate_7d"),
    tp.rename(min_3d,           "amount_min_3d"),
    tp.rename(max_3d,           "amount_max_3d"),
    tp.rename(ratio_to_mean,    "amount_ratio_to_mean_7d"),
    # Last-N-events features
    tp.rename(last3_sum,              "amount_sum_last3"),
    tp.rename(last3_max,              "amount_max_last3"),
    tp.rename(last5_sum,              "amount_sum_last5"),
    tp.rename(last5_mean,             "amount_mean_last5"),
    tp.rename(last5_max,              "amount_max_last5"),
    tp.rename(last5_min,              "amount_min_last5"),
    tp.rename(last5_std,              "amount_std_last5"),
    tp.rename(last5_count,            "txn_count_last5"),
    tp.rename(last5_foreign_sum,      "foreign_count_last5"),
    tp.rename(last10_sum,             "amount_sum_last10"),
    tp.rename(last10_mean,            "amount_mean_last10"),
    tp.rename(last10_max,             "amount_max_last10"),
    # Calendar features
    tp.rename(hour_of_day,      "hour_of_day"),
    tp.rename(day_of_week,      "day_of_week"),
    tp.rename(day_of_month,     "day_of_month"),
    tp.rename(month,            "month"),
)

result = tp.evaluate(features, {node: transactions})

print("\n=== Final Feature EventSet ===")
print(result)

# ─────────────────────────────────────────────
# 8. EXPORT TO PANDAS
# ─────────────────────────────────────────────
df = result.get_arbitrary_index_data().to_dataframe()
print("\n=== Pandas DataFrame (first 10 rows) ===")
print(df.head(10).to_string())
print(f"\nShape: {df.shape}")
