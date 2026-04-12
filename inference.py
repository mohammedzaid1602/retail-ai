from server.retail_ai_environment import RetailAiEnvironment
from models import RetailAiAction


def predict(input_data=None):
    """
    OpenEnv inference entry point.
    Runs one short episode using simple heuristic logic.
    """

    env = RetailAiEnvironment()

    print("[START] Retail AI Episode", flush=True)

    obs = env.reset()
    total_reward = 0

    for _ in range(10):  # short run
        action = RetailAiAction(
            price_deltas=[0.02, -0.01, 0.0, 0.01],
            restock_units=[10, 15, 5, 8],
            discount_pcts=[0.0, 5.0, 0.0, 10.0],
        )

        obs = env.step(action)
        reward = obs.reward or 0
        total_reward += reward

        # ✅ REQUIRED STEP LOG
        print(
            f"[STEP] step={obs.step} reward={reward:.2f} profit={obs.total_profit:.2f} roi={obs.roi:.4f}",
            flush=True
        )

        if obs.done:
            break

    # ✅ REQUIRED END LOG
    print(
        f"[END] steps={obs.step} total_reward={total_reward:.2f} final_profit={obs.total_profit:.2f} roi={obs.roi:.4f}",
        flush=True
    )

    return {
        "status": "success",
        "final_profit": obs.total_profit,
        "roi": obs.roi,
        "steps": obs.step,
        "total_reward": total_reward,
    }


if __name__ == "__main__":
    predict()
