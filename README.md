---
title: Retail AI Environment Server
emoji: 🛒
colorFrom: yellow
colorTo: red
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - retail
  - dynamic-pricing
---

# Retail AI RL Environment

A **mini reinforcement-learning environment** for retail decision-making built
on the [OpenEnv](https://github.com/meta-pytorch/OpenEnv) framework.

## Problem Statement

Indian SMB retailers waste margin through:
- **Static pricing** that ignores demand elasticity and seasonality
- **Guesswork restocking** that leads to stockouts or capital locked in dead stock
- **Missed discount windows** — discounting too late (stock already old) or
  too early (kills margin)

This environment lets an RL agent learn all three skills simultaneously.

---

## Three Tasks

| # | Task | Agent Lever | Reward Signal |
|---|------|-------------|---------------|
| 1 | **Dynamic Pricing** | `price_deltas` ∈ [−0.30, +0.30] | margin per unit sold |
| 2 | **Smart Restocking** | `restock_units` ≥ 0 | avoids stockout penalty & overstock cost |
| 3 | **Situational Offers** | `discount_pcts` ∈ [0, 50] | demand boost × season × product age |

---

## Action Space

```python
RetailAiAction(
    price_deltas  = [0.05, -0.03, 0.0, 0.02],   # per-product fractional price change
    restock_units = [20, 30, 10, 15],             # units to reorder per product
    discount_pcts = [0.0, 5.0, 0.0, 10.0],       # discount % per product
)
```

## Observation Space

```python
RetailAiObservation(
    prices             = [...],   # current selling prices
    stock_levels       = [...],   # units in stock
    sales_last_step    = [...],   # units sold last step
    demand_signals     = [...],   # normalised demand [0,1]
    product_ages_days  = [...],   # days since last restock
    is_peak_season     = [...],   # bool — seasonal peak?
    active_discounts   = [...],   # current discount %
    total_revenue      = ...,
    total_profit       = ...,
    roi                = ...,     # profit / cost_invested
    stockout_count     = ...,
    overstock_penalty  = ...,
    step               = ...,
    done               = ...,
    reward             = ...,
)
```

## Products

| Product | Base Price | Cost Price | Peak Season |
|---------|-----------|-----------|-------------|
| Cement 50 kg | ₹380 | ₹280 | Oct–Feb |
| Asian Paints 1 L | ₹220 | ₹150 | Mar–May |
| Steel Rod 12 mm | ₹650 | ₹490 | Sep–Nov |
| Putty 40 kg | ₹560 | ₹400 | Mar–Jun |

## Reward Function

```
reward = Σ_products [
    (effective_price − cost_price) × units_sold   # margin
    + seasonal_bonus × units_sold (if peak)        # ₹50/unit in peak
    − stockout_penalty (₹500 flat if stock = 0)
    − restock_cost × 0.1                           # capital holding fraction
    − overstock_penalty (if stock > 75 % capacity)
]
```

Episode length: **52 steps** (weekly, ~1 year).

---

## Quick Start

```python
from retail_ai import RetailAiAction, RetailAiEnv

env = RetailAiEnv.from_docker_image("retail_ai-env:latest")
try:
    result = env.reset()
    for _ in range(52):
        action = RetailAiAction(
            price_deltas=[0.03, -0.02, 0.0, 0.05],
            restock_units=[15, 25, 8, 12],
            discount_pcts=[0.0, 0.0, 5.0, 0.0],
        )
        result = env.step(action)
        print(f"Step {result.observation.step} | "
              f"Reward {result.reward:.2f} | "
              f"ROI {result.observation.roi:.4f}")
finally:
    env.close()
```

## Building & Running

```bash
# Build Docker image
docker build -t retail_ai-env:latest -f server/Dockerfile .

# Run locally
docker run -p 8000:8000 retail_ai-env:latest

# Or without Docker
uv run server
```

## Deploy to Hugging Face Spaces

```bash
openenv push --repo-id royal-mohammed-zaid/retail-ai-env
```