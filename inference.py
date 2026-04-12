from server.retail_ai_environment import RetailAiEnvironment
from models import RetailAiAction


def predict(input_data=None):
    """
    OpenEnv inference entry point.
    Runs one short episode using simple heuristic logic.
    """

    env = RetailAiEnvironment()
    obs = env.reset()

    total_reward = 0

    for _ in range(10):  # short run (not full 52 steps)
        # Simple baseline strategy (you can improve later)
        action = RetailAiAction(
            price_deltas=[0.02, -0.01, 0.0, 0.01],
            restock_units=[10, 15, 5, 8],
            discount_pcts=[0.0, 5.0, 0.0, 10.0],
        )

        obs = env.step(action)
        total_reward += obs.reward or 0

        if obs.done:
            break

    return {
        "status": "success",
        "final_profit": obs.total_profit,
        "roi": obs.roi,
        "steps": obs.step,
        "total_reward": total_reward,
    }
