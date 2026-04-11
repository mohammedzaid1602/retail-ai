# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Retail AI Environment.

A retail RL environment with three interleaved tasks:
  1. Dynamic Pricing   – agent adjusts price based on demand signals
  2. Smart Restocking  – agent decides reorder quantities for ROI
  3. Situational Offers – agent triggers discounts based on season,
                          product age, and sales velocity
"""

from typing import Dict, List, Optional
from openenv.core.env_server.types import Action, Observation
from pydantic import Field


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class RetailAiAction(Action):
    """
    Combined action for the Retail AI environment.

    The agent controls all three levers simultaneously for every product:

    Attributes:
        price_deltas:   Fractional price changes per product, e.g. [-0.05, 0.0, 0.08].
                        Clamped to [-0.30, +0.30] internally.
        restock_units:  Number of units to reorder per product (non-negative integers).
        discount_pcts:  Discount percentage to apply per product [0, 50].
    """

    price_deltas: List[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0],
        description="Fractional price change per product, e.g. -0.05 = −5 %",
    )
    restock_units: List[int] = Field(
        default_factory=lambda: [0, 0, 0, 0],
        description="Units to reorder per product (≥ 0)",
    )
    discount_pcts: List[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0],
        description="Discount percentage per product [0, 50]",
    )


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class RetailAiObservation(Observation):
    """
    Rich observation returned after every step.

    Attributes:
        prices:            Current selling price per product.
        stock_levels:      Units in stock per product.
        sales_last_step:   Units sold in the last step per product.
        demand_signals:    Normalised demand score [0, 1] per product.
        product_ages_days: Days since last restock per product.
        is_peak_season:    Whether each product is in its seasonal peak.
        active_discounts:  Currently active discount % per product.
        total_revenue:     Cumulative revenue this episode.
        total_profit:      Cumulative profit this episode.
        roi:               Return-on-investment = profit / (cost_invested + ε).
        stockout_count:    Number of times any product hit zero stock.
        overstock_penalty: Running overstock holding-cost penalty.
        step:              Current step index.
        done:              True when episode ends.
        reward:            Reward for this step.
        info:              Arbitrary diagnostic dict.
    """

    # Per-product vectors (length == num_products)
    prices: List[float] = Field(default_factory=list)
    stock_levels: List[int] = Field(default_factory=list)
    sales_last_step: List[int] = Field(default_factory=list)
    demand_signals: List[float] = Field(default_factory=list)
    product_ages_days: List[int] = Field(default_factory=list)
    is_peak_season: List[bool] = Field(default_factory=list)
    active_discounts: List[float] = Field(default_factory=list)

    # Episode-level scalars
    total_revenue: float = Field(default=0.0)
    total_profit: float = Field(default=0.0)
    roi: float = Field(default=0.0)
    stockout_count: int = Field(default=0)
    overstock_penalty: float = Field(default=0.0)

    # Step metadata
    step: int = Field(default=0)
    done: bool = Field(default=False)
    reward: Optional[float] = Field(default=None)
    info: Dict = Field(default_factory=dict)