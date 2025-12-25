import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================
# 1. PARAMETERS
# ============================================================

T = 300

# Regime dynamics
mu_trend = 0.002
mu_mr = -0.002
sigma = 0.01
p_switch = 0.05

# Trading
transaction_cost = 0.001
theta_enter = 0.7
theta_exit = 0.4

# Volatility scaling
target_vol = 0.01
vol_window = 20
max_leverage = 1.5

# ============================================================
# 2. SIMULATE HIDDEN REGIMES
# ============================================================

regime = np.zeros(T, dtype=int)
regime[0] = 1

for t in range(1, T):
    if np.random.rand() < p_switch:
        regime[t] = 1 - regime[t-1]
    else:
        regime[t] = regime[t-1]

# ============================================================
# 3. GENERATE RETURNS
# ============================================================

returns = np.zeros(T)
for t in range(T):
    mu = mu_trend if regime[t] == 1 else mu_mr
    returns[t] = mu + np.random.normal(0, sigma)

# ============================================================
# 4. REALIZED VOLATILITY
# ============================================================

realized_vol = np.zeros(T)
for t in range(T):
    if t < vol_window:
        realized_vol[t] = sigma
    else:
        realized_vol[t] = np.std(returns[t-vol_window:t])

# ============================================================
# 5. BELIEF UPDATE (REGIME-SWITCH AWARE)
# ============================================================

def update_belief(prev_belief, r):
    like_trend = np.exp(-(r - mu_trend)**2 / (2 * sigma**2))
    like_mr = np.exp(-(r - mu_mr)**2 / (2 * sigma**2))

    posterior = prev_belief * like_trend
    posterior /= (prev_belief * like_trend + (1 - prev_belief) * like_mr)

    # Regime-switch adjustment
    posterior = (1 - p_switch) * posterior + p_switch * (1 - posterior)

    return posterior

# ============================================================
# 6. BELIEF + VOLATILITY SCALED STRATEGY
# ============================================================

belief = np.zeros(T)
belief[0] = 0.5

position_size = 0.0
pnl = 0.0
pnl_path = []

for t in range(1, T):

    belief[t] = update_belief(belief[t-1], returns[t])

    # Confidence scaling
    if belief[t] > theta_enter:
        conf_scale = (belief[t] - theta_enter) / (1 - theta_enter)
    else:
        conf_scale = 0.0

    # Volatility scaling
    vol_scale = target_vol / realized_vol[t]
    vol_scale = min(vol_scale, max_leverage)

    new_position_size = conf_scale * vol_scale

    # Transaction cost on position change
    pnl -= transaction_cost * abs(new_position_size - position_size)

    # PnL contribution
    pnl += position_size * returns[t]

    position_size = new_position_size
    pnl_path.append(pnl)

# ============================================================
# 7. NAIVE MOMENTUM BENCHMARK
# ============================================================

mom_position = 0
mom_pnl = 0.0
mom_pnl_path = []

for t in range(1, T):

    if mom_position == 0 and returns[t-1] > 0:
        mom_position = 1
        mom_pnl -= transaction_cost

    elif mom_position == 1:
        mom_pnl += returns[t]
        if returns[t-1] < 0:
            mom_position = 0
            mom_pnl -= transaction_cost

    mom_pnl_path.append(mom_pnl)

# ============================================================
# 8. METRICS
# ============================================================

def sharpe(pnl_series):
    rets = np.diff([0] + pnl_series)
    if np.std(rets) == 0:
        return 0
    return np.mean(rets) / np.std(rets) * np.sqrt(252)

def max_drawdown(pnl_series):
    cum = np.array(pnl_series)
    peak = np.maximum.accumulate(cum)
    return np.min(cum - peak)

print("\n===== PERFORMANCE =====")
print("Belief + Vol Scaled PnL:", round(pnl, 4))
print("Naive Momentum PnL:", round(mom_pnl, 4))
print("Belief Sharpe:", round(sharpe(pnl_path), 2))
print("Momentum Sharpe:", round(sharpe(mom_pnl_path), 2))
print("Belief Max Drawdown:", round(max_drawdown(pnl_path), 4))
print("Momentum Max Drawdown:", round(max_drawdown(mom_pnl_path), 4))

# ============================================================
# 9. PLOTS
# ============================================================

plt.figure(figsize=(14,5))
plt.plot(belief, label="Belief (Trend Probability)")
plt.axhline(theta_enter, linestyle="--", color="green", label="Enter Threshold")
plt.axhline(theta_exit, linestyle="--", color="red", label="Exit Threshold")
plt.legend()
plt.title("Belief Over Time")
plt.show()

plt.figure(figsize=(14,5))
plt.plot(pnl_path, label="Belief + Vol Scaling")
plt.plot(mom_pnl_path, label="Naive Momentum")
plt.legend()
plt.title("PnL Comparison")
plt.show()
