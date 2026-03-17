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
import json
import argparse

filter_threshold = 0.9


def filter_valuegain(directory, filtered_directory):
    """filter memory by experience's valueGain, delete experience whose valueGain is smaller than filter_threshold

    Keyword arguments:
    directory -- the input directory of MemoryCards, like "./ecl/memory/MemoryCards.json"
    filtered_directory -- the output directory of filtered MemoryCards, like "./ecl/memory/MemoryCards.json"
    """
    with open(directory) as file:
        content = json.load(file)
        new_content = []
        for memorypiece in content:
            experiences = memorypiece.get("experiences")
            filtered_experienceList = []

            if experiences is not None:
                print("origin:", len(experiences))
                for experience in experiences:
                    valueGain = experience.get("valueGain")
                    print(valueGain)
                    if valueGain >= filter_threshold:
                        filtered_experienceList.append(experience)
                print(len(experiences))
                memorypiece["experiences"] = filtered_experienceList
                new_content.append(memorypiece)
            else:
                new_content.append(memorypiece)
        file.close()
    with open(filtered_directory, "w") as file:
        json.dump(content, file)
        file.close()


def main():
    global filter_threshold
    parser = argparse.ArgumentParser(description="Process some directories.")
    parser.add_argument(
        "threshold", type=float, help="The filtered threshold for experiences"
    )
    parser.add_argument("directory", type=str, help="The directory to process")
    parser.add_argument("filtered_directory", type=str, help="The directory for output")

    args = parser.parse_args()
    filter_threshold = args.threshold
    filter_valuegain(args.directory, args.filtered_directory)


if __name__ == "__main__":
    main()
