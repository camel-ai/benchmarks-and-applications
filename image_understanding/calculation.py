# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
import os
import argparse
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", default="./LaVIN", type=str)

eval_type_dict = {
    "Perception": [
        "existence",
        "count",
        "position",
        "color",
        "posters",
        "celebrity",
        "scene",
        "landmark",
        "artwork",
        "OCR",
    ],
    "Cognition": [
        "commonsense_reasoning",
        "numerical_calculation",
        "text_translation",
        "code_reasoning",
    ],
}


class calculate_metrics:
    def divide_chunks(self, items, n=2):
        for i in range(0, len(items), n):
            yield items[i : i + n]

    def parse_pred_ans(self, pred_ans):
        pred_label = None
        if pred_ans in ["yes", "no"]:
            pred_label = pred_ans
        else:
            prefix_pred_ans = pred_ans[:4]
            if "yes" in prefix_pred_ans:
                pred_label = "yes"
            elif "no" in prefix_pred_ans:
                pred_label = "no"
            else:
                pred_label = "other"
        return pred_label

    def compute_metric(self, gts, preds):
        assert len(gts) == len(preds)

        label_map = {
            "yes": 1,
            "no": 0,
            "other": -1,
        }

        gts = [label_map[x] for x in gts]
        preds = [label_map[x] for x in preds]

        acc = accuracy_score(gts, preds)

        clean_gts = []
        clean_preds = []
        other_num = 0
        for gt, pred in zip(gts, preds):
            if pred == -1:
                other_num += 1
                continue
            clean_gts.append(gt)
            clean_preds.append(pred)

        if len(clean_gts) > 0:
            conf_mat = confusion_matrix(clean_gts, clean_preds, labels=[1, 0])
            precision = precision_score(clean_gts, clean_preds, average="binary")
            recall = recall_score(clean_gts, clean_preds, average="binary")
            tp, fn = conf_mat[0]
            fp, tn = conf_mat[1]
        else:
            tp, fn, fp, tn = 0, 0, 0, 0
            precision, recall = 0, 0

        metric_dict = {
            "TP": tp,
            "FN": fn,
            "TN": tn,
            "FP": fp,
            "precision": precision,
            "recall": recall,
            "other_num": other_num,
            "acc": acc,
        }

        return metric_dict

    def process_result(self, results_dir):
        if not os.path.exists(results_dir):
            print(f"Error: Directory not found - {results_dir}")
            print("Current working directory:", os.getcwd())
            return

        print(f"Checking directory: {results_dir}")
        print("Directory contents:")
        for item in os.listdir(results_dir):
            print(f"  {item}")

        for eval_type, task_name_list in eval_type_dict.items():
            print("=" * 20, eval_type, "=" * 20)

            scores = 0
            task_score_dict = dict()

            for task_name in task_name_list:
                task_txt = os.path.join(results_dir, task_name + ".txt")
                print(f"Processing: {task_txt}")

                # Check if file exists
                if not os.path.exists(task_txt):
                    print(f"File not found, skipping: {task_txt}")
                    continue

                try:
                    with open(task_txt, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    # Remove empty lines
                    lines = [line.strip() for line in lines if line.strip()]
                    print(f"Read {len(lines)} lines of data")

                except Exception as e:
                    print(f"Error reading file {task_txt}: {e}")
                    continue

                if len(lines) == 0:
                    print(f"File is empty, skipping: {task_txt}")
                    continue

                chunk_lines = list(self.divide_chunks(lines))
                img_num = len(chunk_lines)
                task_other_ans_num = 0
                task_score = 0
                acc_plus_correct_num = 0
                gts = []
                preds = []

                for img_idx, img_items in enumerate(chunk_lines):
                    if len(img_items) != 2:
                        print(
                            f"Warning: Image {img_idx} should have 2 questions, but has {len(img_items)}"
                        )
                        continue

                    img_correct_num = 0

                    for item_idx, img_item in enumerate(img_items):
                        try:
                            parts = img_item.split("\t")
                            if len(parts) != 4:
                                print(
                                    f"Format error - Image {img_idx}, Question {item_idx}: Expected 4 fields, got {len(parts)}"
                                )
                                print(f"Content: {repr(img_item)}")
                                continue

                            img_name, question, gt_ans, pred_ans = parts
                            gt_ans = gt_ans.lower().strip()
                            pred_ans = pred_ans.lower().strip()

                            if gt_ans not in ["yes", "no"]:
                                print(
                                    f"Warning: GT answer should be yes/no, but got: '{gt_ans}'"
                                )

                            pred_ans = self.parse_pred_ans(pred_ans)
                            gts.append(gt_ans)
                            preds.append(pred_ans)

                            if gt_ans == pred_ans:
                                img_correct_num += 1

                            if pred_ans not in ["yes", "no"]:
                                task_other_ans_num += 1

                        except Exception as e:
                            print(
                                f"Processing error - Image {img_idx}, Question {item_idx}: {e}"
                            )
                            continue

                    if img_correct_num == 2:
                        acc_plus_correct_num += 1

                if len(gts) == 0:
                    print(f"No valid data for: {task_name}")
                    continue

                metric_dict = self.compute_metric(gts, preds)
                acc_plus = acc_plus_correct_num / img_num if img_num > 0 else 0
                metric_dict["acc_plus"] = acc_plus

                for k, v in metric_dict.items():
                    if k in ["acc", "acc_plus"]:
                        task_score += v * 100

                task_score_dict[task_name] = task_score
                scores += task_score

                print(
                    f"{task_name}: ACC={metric_dict['acc']:.3f}, ACC+={metric_dict['acc_plus']:.3f}"
                )

            print(f"Total score: {scores}\n")
            for task_name, score in task_score_dict.items():
                print(f"\t{task_name}: {score}")
            print()

        return


if __name__ == "__main__":
    cal = calculate_metrics()
    args = parser.parse_args()
    results_dir = args.results_dir
    cal.process_result(results_dir)
