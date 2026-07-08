from collections import Counter, defaultdict

from src.detector import fix_mojibake


def evaluate_predictions(predictions, ground_truth):
    predictions = fix_mojibake(predictions)
    ground_truth = fix_mojibake(ground_truth)

    pred_by_id = {item["id"]: item for item in predictions}
    truth_by_id = {item["id"]: item for item in ground_truth}
    missing_predictions = sorted(set(truth_by_id) - set(pred_by_id))
    extra_predictions = sorted(set(pred_by_id) - set(truth_by_id))

    tp = fp = fn = tn = 0
    false_negatives = []
    false_positives = []
    type_mismatches = []
    type_total = Counter()
    type_correct = Counter()

    for item_id, truth in truth_by_id.items():
        pred = pred_by_id.get(item_id)
        if pred is None:
            fn += 1
            false_negatives.append({"id": item_id, "truth_type": truth.get("hallucination_type")})
            continue

        truth_is_hallucination = bool(truth.get("is_hallucination"))
        pred_is_hallucination = bool(pred.get("is_hallucination"))
        truth_type = truth.get("hallucination_type")
        pred_type = pred.get("hallucination_type")

        if truth_is_hallucination:
            type_total[truth_type] += 1

        if pred_is_hallucination and truth_is_hallucination:
            tp += 1
            if truth_type == pred_type:
                type_correct[truth_type] += 1
            else:
                type_mismatches.append(
                    {"id": item_id, "truth_type": truth_type, "predicted_type": pred_type}
                )
        elif pred_is_hallucination and not truth_is_hallucination:
            fp += 1
            false_positives.append({"id": item_id, "predicted_type": pred_type})
        elif not pred_is_hallucination and truth_is_hallucination:
            fn += 1
            false_negatives.append({"id": item_id, "truth_type": truth_type})
        else:
            tn += 1

    total = len(truth_by_id)
    predicted_hallucinations = sum(1 for item in predictions if item.get("is_hallucination"))
    truth_hallucinations = sum(1 for item in ground_truth if item.get("is_hallucination"))

    type_accuracy = {}
    for hallucination_type, count in type_total.items():
        type_accuracy[hallucination_type] = {
            "correct": type_correct[hallucination_type],
            "total": count,
            "accuracy": safe_divide(type_correct[hallucination_type], count),
        }

    return {
        "total": total,
        "predicted_hallucinations": predicted_hallucinations,
        "truth_hallucinations": truth_hallucinations,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "metrics": {
            "recall": safe_divide(tp, tp + fn),
            "precision": safe_divide(tp, tp + fp),
            "accuracy": safe_divide(tp + tn, total),
            "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
        },
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "type_mismatches": type_mismatches,
        "type_accuracy": dict(sorted(type_accuracy.items())),
        "missing_predictions": missing_predictions,
        "extra_predictions": extra_predictions,
    }


def summarize_error_causes(evaluation):
    causes = []
    if evaluation["false_negatives"]:
        causes.append("漏报通常来自回复表述较委婉、知识库限制需要推理才能发现的 case。")
    if evaluation["false_positives"]:
        causes.append("误报通常来自模型过度严格，把合理转述也判断成知识库外扩写。")
    if evaluation["type_mismatches"]:
        by_truth_type = defaultdict(int)
        for item in evaluation["type_mismatches"]:
            by_truth_type[item["truth_type"]] += 1
        summary = "、".join(f"{key} {value} 条" for key, value in sorted(by_truth_type.items()))
        causes.append(f"类型错分主要集中在：{summary}。")
    if not causes:
        causes.append("本次没有漏报或误报；剩余风险主要是不同 LLM 多次运行时可能出现轻微分类波动。")
    return causes


def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 4)
