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
from utils.poster_eval_utils import (
    get_answers_and_remove_answers,
    get_poster_text,
    get_questions,
)
from camel.types import ModelType
import argparse
import os
import json


os.environ["OPENAI_API_KEY"] = ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper_folder", type=str, default="path/to/data")
    parser.add_argument("--model_name", type=str, default="4o")
    args = parser.parse_args()

    paper_text = get_poster_text(os.path.join(args.paper_folder, "pdf", "paper.pdf"))

    if args.model_name == "4o":
        model_type = ModelType.GPT_4O
    elif args.model_name == "o3":
        model_type = ModelType.O3
    elif args.model_name == "gemini":
        model_type = ModelType.GEMINI_2_5_PRO

    detail_qa = get_questions(paper_text, "detail", model_type)
    understanding_qa = get_questions(paper_text, "understanding", model_type)

    detail_q, detail_a, detail_aspects = get_answers_and_remove_answers(detail_qa)
    understanding_q, understanding_a, understanding_aspects = (
        get_answers_and_remove_answers(understanding_qa)
    )

    final_qa = {}
    detail_qa = {
        "questions": detail_q,
        "answers": detail_a,
        "aspects": detail_aspects,
    }

    understanding_qa = {
        "questions": understanding_q,
        "answers": understanding_a,
        "aspects": understanding_aspects,
    }
    final_qa["detail"] = detail_qa
    final_qa["understanding"] = understanding_qa

    with open(os.path.join(args.paper_folder, f"{args.model_name}_qa.json"), "w") as f:
        json.dump(final_qa, f, indent=4)
