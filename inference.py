import os
from openai import OpenAI

from server.retail_ai_environment import RetailAiEnvironment
from models import RetailAiAction


# ✅ REQUIRED: use provided env variables
client = OpenAI(
    base_url=os.environ["API_BASE_URL"],
    api_key=os.environ["API_KEY"],
)


def get_action_from_llm(obs):
    prompt = f"""
You are a retail AI agent.

Decide actions for 4 products:
Return ONLY JSON like:
{{
  "price_deltas": [...],
  "restock_units": [...],
  "discount_pcts": [...]
}}

Observation:
Prices: {obs.prices}
Stock: {obs.stock_levels}
Demand: {obs.demand_signals}
Age: {obs.product_ages_days}
Peak: {obs.is_peak_season}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    text = response.choices[0].message.content.strip()

    try:
        import json
        data = json.loads(text)

        return RetailAiAction(
            price_deltas=data["price_deltas"],
            restock_units=data["restock_units"],
            discount_pcts=data["discount_pcts"],
        )
    except:
        # fallback (important for stability)
        return RetailAiAction(
            price_deltas=[0.01, 0.0, 0.0, 0.01],
            restock_units=[10, 10, 5, 5],
            discount_pcts=[0.0, 5.0, 0.0, 5.0],
        )


def predict(input_data=None):
    env = RetailAiEnvironment()

    print("[START] Retail AI Episode", flush=True)

    obs = env.reset()
    total_reward = 0

    for _ in range(5):  # keep small for speed
        action = get_action_from_llm(obs)

        obs = env.step(action)
        reward = obs.reward or 0
        total_reward += reward

        print(
            f"[STEP] step={obs.step} reward={reward:.2f} profit={obs.total_profit:.2f}",
            flush=True
        )

        if obs.done:
            break

    print(
        f"[END] steps={obs.step} total_reward={total_reward:.2f} profit={obs.total_profit:.2f}",
        flush=True
    )

    return {"status": "success"}


if __name__ == "__main__":
    predict()
