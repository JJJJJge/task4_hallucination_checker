import argparse
import json
import sys
from pathlib import Path

from src.detector import DetectorError, LLMDetector, MockDetector, fix_mojibake
from src.evaluator import evaluate_predictions, summarize_error_causes


def configure_output_encoding():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return fix_mojibake(json.load(file))


def save_json(file_path, data):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8-sig") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def build_parser():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="客服回复幻觉检测器")
    parser.add_argument("--mode", choices=["llm", "mock"], default="llm", help="检测模式，默认调用真实 LLM API。")
    parser.add_argument("--replies", default=str(base_dir / "data" / "task4_replies.json"), help="客服回复数据路径。")
    parser.add_argument(
        "--ground-truth",
        default=str(base_dir / "data" / "task4_ground_truth.json"),
        help="人工标注文件路径。",
    )
    parser.add_argument("--output-dir", default=str(base_dir / "output"), help="结果输出目录。")
    parser.add_argument("--limit", type=int, default=None, help="只检测前 N 条，便于调试。")
    return parser


def create_detector(mode):
    if mode == "mock":
        return MockDetector()
    return LLMDetector()


def print_summary(evaluation, predictions_path, evaluation_path):
    matrix = evaluation["confusion_matrix"]
    metrics = evaluation["metrics"]

    print("\n=== 客服回复幻觉检测结果 ===")
    print(f"检测总数：{evaluation['total']}")
    print(f"预测幻觉数：{evaluation['predicted_hallucinations']}")
    print(f"人工标注幻觉数：{evaluation['truth_hallucinations']}")
    print(f"TP/FP/FN/TN：{matrix['tp']} / {matrix['fp']} / {matrix['fn']} / {matrix['tn']}")
    print(f"检出率 Recall：{metrics['recall']:.2%}")
    print(f"准确率 Precision：{metrics['precision']:.2%}")
    print(f"总体 Accuracy：{metrics['accuracy']:.2%}")
    print(f"F1：{metrics['f1']:.2%}")

    false_negatives = evaluation["false_negatives"]
    false_positives = evaluation["false_positives"]
    type_mismatches = evaluation["type_mismatches"]

    print("\n漏报：", format_id_list(false_negatives, "无"))
    print("误报：", format_id_list(false_positives, "无"))
    print("类型错分：", format_type_mismatches(type_mismatches))
    print(f"\n预测结果文件：{predictions_path}")
    print(f"评估结果文件：{evaluation_path}")
    print("成功标志：检测完成，并已生成 predictions.json 与 evaluation.json。")


def format_id_list(items, empty_text):
    if not items:
        return empty_text
    return "、".join(item["id"] for item in items)


def format_type_mismatches(items):
    if not items:
        return "无"
    return "、".join(
        f"{item['id']}({item['truth_type']} -> {item['predicted_type']})" for item in items
    )


def main():
    parser = build_parser()
    args = parser.parse_args()

    replies_path = Path(args.replies)
    ground_truth_path = Path(args.ground_truth)
    output_dir = Path(args.output_dir)

    try:
        replies = load_json(replies_path)
        ground_truth = load_json(ground_truth_path)
        if args.limit is not None:
            replies = replies[: args.limit]
            allowed_ids = {item["id"] for item in replies}
            ground_truth = [item for item in ground_truth if item["id"] in allowed_ids]

        print("=== 客服回复幻觉检测器 ===")
        print(f"检测模式：{args.mode}")
        print(f"读取回复数据：{replies_path}，共 {len(replies)} 条")
        print(f"读取人工标注：{ground_truth_path}，共 {len(ground_truth)} 条")

        detector = create_detector(args.mode)
        predictions = detector.detect_many(replies)
        evaluation = evaluate_predictions(predictions, ground_truth)
        evaluation["error_cause_summary"] = summarize_error_causes(evaluation)

        predictions_path = output_dir / "predictions.json"
        evaluation_path = output_dir / "evaluation.json"
        save_json(predictions_path, predictions)
        save_json(evaluation_path, evaluation)

        print_summary(evaluation, predictions_path, evaluation_path)
    except DetectorError as exc:
        print(f"\n检测失败：{exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"\n文件不存在：{exc}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as exc:
        print(f"\nJSON 格式错误：{exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    configure_output_encoding()
    raise SystemExit(main())
