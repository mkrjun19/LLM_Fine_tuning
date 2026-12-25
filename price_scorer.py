import json
import re
from typing import Dict, Optional, Tuple


def extract_price(text: Optional[str]) -> Optional[float]:
    if not text:
        return None

    fenced = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    fenced = fenced.replace("```", "")

    matches = re.findall(
        r"(?<![\w])(?:USD\s*)?\$?\s*([0-9]+(?:\.[0-9]{1,2})?)",
        fenced,
        flags=re.IGNORECASE,
    )
    if not matches:
        return None

    try:
        return float(matches[-1])
    except ValueError:
        return None


def extract_gold(record: Dict) -> Optional[float]:
    gold = record.get("response")
    if gold is None:
        gold = record.get("completion")
    if gold is None:
        return None
    if isinstance(gold, (int, float)):
        return float(gold)
    return extract_price(str(gold))


def score_record(record: Dict, index: int = 0) -> Dict:
    predicted = extract_price(record.get("model_response"))
    expected = extract_gold(record)

    if predicted is None:
        exact_match = 0.0
        within_one = 0.0
        abs_error = None
        valid_number = 0.0
    else:
        valid_number = 1.0
        if expected is None:
            exact_match = 0.0
            within_one = 0.0
            abs_error = None
        else:
            abs_error = abs(predicted - expected)
            exact_match = 1.0 if abs_error < 0.005 else 0.0
            within_one = 1.0 if abs_error <= 1.0 else 0.0

    if exact_match:
        reward = 1.0
    elif within_one:
        reward = 0.7
    elif valid_number:
        reward = 0.2
    else:
        reward = 0.0

    normalized_error = None if abs_error is None else round(abs_error, 4)
    metrics_list = [
        {"name": "valid_number", "value": valid_number},
        {"name": "exact_match", "value": exact_match},
        {"name": "within_one_dollar", "value": within_one},
    ]
    if normalized_error is not None:
        metrics_list.append({"name": "absolute_error", "value": normalized_error})

    return {
        "index": index,
        "aggregate_reward_score": reward,
        "metrics_list": metrics_list,
    }
