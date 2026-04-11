# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Retail AI Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import RetailAiAction, RetailAiObservation


class RetailAiEnv(
    EnvClient[RetailAiAction, RetailAiObservation, State]
):
    """
    Client for the Retail AI RL Environment.

    Maintains a persistent WebSocket connection.  Each client instance gets
    its own environment session on the server.

    Example::

        with RetailAiEnv(base_url="http://localhost:8000") as env:
            result = env.reset()
            print(result.observation.prices)

            action = RetailAiAction(
                price_deltas=[0.05, -0.03, 0.0, 0.02],
                restock_units=[20, 30, 10, 15],
                discount_pcts=[0.0, 5.0, 0.0, 10.0],
            )
            result = env.step(action)
            print(result.observation.reward)
    """

    def _step_payload(self, action: RetailAiAction) -> Dict:
        return {
            "price_deltas": action.price_deltas,
            "restock_units": action.restock_units,
            "discount_pcts": action.discount_pcts,
        }

    def _parse_result(self, payload: Dict) -> StepResult[RetailAiObservation]:
        obs_data = payload.get("observation", {})
        observation = RetailAiObservation(
            prices=obs_data.get("prices", []),
            stock_levels=obs_data.get("stock_levels", []),
            sales_last_step=obs_data.get("sales_last_step", []),
            demand_signals=obs_data.get("demand_signals", []),
            product_ages_days=obs_data.get("product_ages_days", []),
            is_peak_season=obs_data.get("is_peak_season", []),
            active_discounts=obs_data.get("active_discounts", []),
            total_revenue=obs_data.get("total_revenue", 0.0),
            total_profit=obs_data.get("total_profit", 0.0),
            roi=obs_data.get("roi", 0.0),
            stockout_count=obs_data.get("stockout_count", 0),
            overstock_penalty=obs_data.get("overstock_penalty", 0.0),
            step=obs_data.get("step", 0),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            info=obs_data.get("info", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )