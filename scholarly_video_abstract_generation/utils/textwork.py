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
import re
import json
import ast
import regex

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from typing import Any, Dict, List, Union

try:
    import demjson3  # pip install demjson3
except ImportError:
    demjson3 = None

try:
    import json5  # pip install json5
except ImportError:
    json5 = None

JSONType = Union[Dict[str, Any], List[Any]]


def read_pdf(pdf):
    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale = 5.0
    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = True

    doc_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    raw_result = doc_converter.convert(pdf)

    raw_markdown = raw_result.document.export_to_markdown()
    text_content = re.compile(r"<!--[\s\S]*?-->").sub("", raw_markdown)
    return text_content


def classify_response(text):
    # Define keywords for affirmative and negative responses
    # affirmative_keywords = {"YES"}
    # negative_keywords = {"NO"}

    # Convert text to lowercase for uniform comparison

    # Check for explicit keywords
    if "NO" in text:
        return False

    # If no direct keywords are found, use sentiment analysis
    # sentiment_score = TextBlob(text).sentiment.polarity  # Sentiment score (-1 to 1)

    return True


def extract_boolean(text):
    # Check if 'YES' or 'NO' is present in the text
    if "YES" or "yes" in text:
        return True
    elif "NO" in text:
        return False
    else:
        raise ValueError("The text must contain either 'YES' or 'NO'.")


def text_to_list(input_text):
    pattern = r"\| (.*?) \| (.*?) \| (.*?) \|"
    matches = re.findall(pattern, input_text)
    # Converting the matches to a list of dictionaries (for better structure)
    video_summary_list = [
        {"SCENE": match[0], "DESCRIPTION": match[1], "TIME_ALLOCATION": match[2]}
        for match in matches
    ]
    # Output the list
    print(video_summary_list)
    return video_summary_list


def merge_dict_keys_values(data_dict):
    if isinstance(data_dict, list):  #
        return " ".join(
            [
                " ".join([f"{key}: {value}" for key, value in data_dict.items()])
                for data_dict in data_dict
            ]
        )
    elif isinstance(data_dict, dict):  #
        return " ".join([f"{key}: {value}" for key, value in data_dict.items()])
    else:
        raise TypeError(
            "Input should be either a dictionary or a list of dictionaries."
        )


def read_log_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            log_content = file.read()
        return log_content
    except FileNotFoundError:
        return f"Error: The file at {file_path} was not found."
    except Exception as e:
        return f"An error occurred: {e}"


def filter_gemini_content(data):
    actual_content = []

    for entry in data:
        # ，
        if "**" in entry["DESCRIPTION"]:
            pass
        else:
            actual_content.append(entry)

    return actual_content


def fix_json_string(input_str):
    input_str = input_str.replace("'", '"')  #

    input_str = re.sub(r'(?<=\w)"(?=\w)', r'\\"', input_str)  #

    input_str = re.sub(r"\\([^\\])", r"\\\\\1", input_str)

    return input_str


def extract_dict(text):
    result_dict = {
        "scenario": "",
        "audio_content": "",
        "style": "",
        "source": "",
        "corresponding_text": "",
        "time_cost": "",
    }

    scenario_match = re.search(r'"scenario":\s*"([^"]+)"', text)
    if scenario_match:
        result_dict["scenario"] = scenario_match.group(1)

    audio_content_match = re.search(r'"audio_content":\s*"([^"]+)"', text)
    if audio_content_match:
        result_dict["audio_content"] = audio_content_match.group(1)

    style_match = re.search(r'"style":\s*"([^"]+)"', text)
    if style_match:
        result_dict["style"] = style_match.group(1)

    source_match = re.search(r'"source":\s*"([^"]+)"', text)
    if source_match:
        result_dict["source"] = source_match.group(1)

    corresponding_text_match = re.search(r'"corresponding_text":\s*"([^"]+)"', text)
    if corresponding_text_match:
        result_dict["corresponding_text"] = corresponding_text_match.group(1)

    time_cost_match = re.search(r'"time_cost":\s*"([^"]+)"', text)
    if time_cost_match:
        result_dict["time_cost"] = time_cost_match.group(1)

    return result_dict


def extract_list_from_text(text):
    mid_match = (
        re.search(r"\[.*\]", text, re.DOTALL)
        .group(0)
        .replace("\n", "")
        .replace('\\"', '"')
    )
    large_matches = re.findall(r"\{[^{}]*\}", mid_match)
    scene_number = len(large_matches)
    result = []
    for i in range(scene_number):
        result_dict = {
            "SCENE": "",
            "DESCRIPTION": "",
            "TIME_ALLOCATION": "",
        }
        current_match = large_matches[i]
        scene_match = re.search(rf'"SCENE{i + 1}":\s*"([^"]+)"', current_match)
        if scene_match:
            result_dict["SCENE"] = scene_match.group(1)

        description_match = re.search(r'"DESCRIPTION":\s*"([^"]+)"', current_match)
        if description_match:
            result_dict["DESCRIPTION"] = description_match.group(1)

        time_cost_match = re.search(r'"TIME_ALLOCATION":\s*"([^"]+)"', current_match)
        if time_cost_match:
            result_dict["TIME_ALLOCATION"] = time_cost_match.group(1)
        result.append(result_dict)
    return result


def correct_string(string):
    stripped_content = string.strip('"')

    corrected_string = '"""' + stripped_content + '"""'

    return corrected_string


def validate_code_syntax(code_str):
    """
    ，。
    ：。

    Returns:
        tuple: (is_valid, error_message)
        - is_valid: bool,
        - error_message: str, ，
    """
    if not code_str:
        return False, ""

    #
    if not code_str.strip().startswith("def animate(self):"):
        return False, " 'def animate(self):' "

    if "self.wait(" not in code_str:
        return False, " 'self.wait(X)' "

    #
    # ：，
    lines = code_str.split("\n")
    in_string = False
    string_char = None  # '  "  """  '''
    string_start_line = None
    is_raw_string = False  #

    for i, line in enumerate(lines, 1):
        j = 0
        while j < len(line):
            # （r"  r'  r"""  r'''）
            if not in_string:
                # （，）
                if j <= len(line) - 4:
                    if line[j : j + 4] in ['r"""', "r'''"]:
                        in_string = True
                        is_raw_string = True
                        string_char = line[j + 1 : j + 4]  # """  '''
                        string_start_line = i
                        j += 4
                        continue
                # /
                if j <= len(line) - 2:
                    if line[j : j + 2] in ['r"', "r'"]:
                        in_string = True
                        is_raw_string = True
                        string_char = line[j + 1]  # "  '
                        string_start_line = i
                        j += 2
                        continue
                #
                if j <= len(line) - 3:
                    if line[j : j + 3] in ['"""', "'''"]:
                        in_string = True
                        is_raw_string = False
                        string_char = line[j : j + 3]
                        string_start_line = i
                        j += 3
                        continue
                # /
                if line[j] in ['"', "'"]:
                    in_string = True
                    is_raw_string = False
                    string_char = line[j]
                    string_start_line = i
                    j += 1
                    continue

            #
            if in_string:
                # （）
                if not is_raw_string and line[j] == "\\" and j < len(line) - 1:
                    #
                    j += 2
                    continue

                #
                if string_char in ['"""', "'''"]:
                    #
                    if j <= len(line) - 3 and line[j : j + 3] == string_char:
                        in_string = False
                        string_char = None
                        string_start_line = None
                        is_raw_string = False
                        j += 3
                        continue
                else:
                    #
                    # ，
                    if line[j] == string_char:
                        # （）
                        if not is_raw_string and j > 0 and line[j - 1] == "\\":
                            j += 1
                            continue
                        in_string = False
                        string_char = None
                        string_start_line = None
                        is_raw_string = False

            j += 1

    #
    if in_string:
        return (
            False,
            f" {string_start_line} （）",
        )

    #
    try:
        compile(code_str, "<string>", "exec")
    except SyntaxError as e:
        error_msg = str(e)
        error_line = getattr(e, "lineno", "")
        error_text = getattr(e, "text", "")
        return (
            False,
            f"（ {error_line} ）：{error_msg}\n：{error_text}",
        )
    except Exception as e:
        return False, f"：{str(e)}"

    return True, ""


def auto_fix_common_string_issues(code_str):
    """
    。

    Returns:
        tuple: (fixed_code, was_fixed)
        - fixed_code:
        - was_fixed:
    """
    if not code_str:
        return code_str, False

    fixed_code = code_str
    was_fixed = False

    # 1:  LaTeX （：r"g = 2     imes -> r"g = 2 \\times）
    #
    lines = fixed_code.split("\n")
    fixed_lines = []

    for i, line in enumerate(lines):
        # （ r"  r' ）
        #  MathTex
        mathtex_match = re.search(r'MathTex\s*\(\s*(r?"[^"]*?)(?:\s*,\s*|\))', line)
        if mathtex_match:
            string_start = mathtex_match.group(1)
            # ，
            if string_start.count('"') == 1:  # ，
                # （）
                #
                if not string_start.endswith('"'):
                    #  LaTeX
                    if "imes" in string_start or "rac" in string_start:
                        #  LaTeX
                        fixed_string = string_start
                        fixed_string = re.sub(r"\s+imes\s*$", r" \\times", fixed_string)
                        fixed_string = re.sub(r"\s+rac\s*$", r" \\frac", fixed_string)
                        fixed_string = re.sub(r"\s+imes\s+", r" \\times ", fixed_string)
                        fixed_string = re.sub(r"\s+rac\s*\{", r" \\frac{", fixed_string)
                        # ，
                        if not fixed_string.endswith('"'):
                            fixed_string += '"'
                        line = line.replace(string_start, fixed_string)
                        was_fixed = True

        fixed_lines.append(line)

    if was_fixed:
        fixed_code = "\n".join(fixed_lines)

    return fixed_code, was_fixed


def extract_code(input_string):
    """
     animate ， markdown 。
    ：，。
    """
    if not input_string:
        return input_string

    # ，
    if not isinstance(input_string, str):
        input_string = str(input_string)

    #  markdown （```python, ```, ）
    #  ```python  ```
    input_string = re.sub(
        r"^```(?:python)?\s*\n?", "", input_string, flags=re.MULTILINE
    )
    #  ```
    input_string = re.sub(r"\n?```\s*$", "", input_string, flags=re.MULTILINE)
    #  ``` （）
    input_string = re.sub(r"^\s*```\s*$", "", input_string, flags=re.MULTILINE)

    #  markdown （）
    input_string = input_string.strip()

    # （）
    #
    if input_string.startswith('"""') and input_string.endswith('"""'):
        input_string = input_string[3:-3].strip()
    elif input_string.startswith("'''") and input_string.endswith("'''"):
        input_string = input_string[3:-3].strip()
    elif input_string.startswith('"') and input_string.endswith('"'):
        input_string = input_string[1:-1].strip()
    elif input_string.startswith("'") and input_string.endswith("'"):
        input_string = input_string[1:-1].strip()

    #  def animate(self):
    animate_match = re.search(r"def animate\(self\):", input_string)
    if not animate_match:
        # ，（）
        cleaned = input_string.strip()
        if cleaned.startswith("def animate(self):"):
            return cleaned
        return input_string

    start_pos = animate_match.start()
    remaining = input_string[start_pos:]

    #  self.wait(X)，
    # ，
    lines = remaining.split("\n")
    in_string = False
    string_char = None
    is_raw_string = False

    last_wait_pos = -1  #  self.wait （ remaining）
    current_pos = 0

    for line_idx, line in enumerate(lines):
        j = 0
        while j < len(line):
            char_pos = current_pos + j

            # /（ validate_code_syntax ）
            if not in_string:
                #
                if j <= len(line) - 4 and line[j : j + 4] in ['r"""', "r'''"]:
                    in_string = True
                    is_raw_string = True
                    string_char = line[j + 1 : j + 4]
                    j += 4
                    continue
                if j <= len(line) - 2 and line[j : j + 2] in ['r"', "r'"]:
                    in_string = True
                    is_raw_string = True
                    string_char = line[j + 1]
                    j += 2
                    continue
                if j <= len(line) - 3 and line[j : j + 3] in ['"""', "'''"]:
                    in_string = True
                    is_raw_string = False
                    string_char = line[j : j + 3]
                    j += 3
                    continue
                if line[j] in ['"', "'"]:
                    in_string = True
                    is_raw_string = False
                    string_char = line[j]
                    j += 1
                    continue
            else:
                #
                if not is_raw_string and line[j] == "\\" and j < len(line) - 1:
                    j += 2
                    continue

                if string_char in ['"""', "'''"]:
                    if j <= len(line) - 3 and line[j : j + 3] == string_char:
                        in_string = False
                        string_char = None
                        is_raw_string = False
                        j += 3
                        continue
                else:
                    if line[j] == string_char:
                        if not is_raw_string and j > 0 and line[j - 1] == "\\":
                            j += 1
                            continue
                        in_string = False
                        string_char = None
                        is_raw_string = False

            # ， self.wait(
            if not in_string:
                if j <= len(line) - 10 and line[j : j + 10] == "self.wait(":
                    #  self.wait(，
                    wait_match = re.search(r"self\.wait\(\s*\d+\s*\)", line[j:])
                    if wait_match:
                        last_wait_pos = char_pos + wait_match.end()

            j += 1

        current_pos += len(line) + 1  # +1 for newline

    #  self.wait，
    if last_wait_pos > 0:
        code = remaining[:last_wait_pos]
    else:
        # ， remaining
        code = remaining

    # ： markdown
    code = re.sub(r"^```(?:python)?\s*\n?", "", code, flags=re.MULTILINE)
    code = re.sub(r"\n?```\s*$", "", code, flags=re.MULTILINE)

    return code.strip()


def replace_animate(file_path, text):
    # ， utf-8
    file_content = None
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "latin1"]
    last_error = None

    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                file_content = f.read()
            break
        except (UnicodeDecodeError, UnicodeError) as e:
            last_error = e
            continue

    if file_content is None:
        error_msg = f" ({', '.join(encodings)}) : {file_path}"
        if last_error:
            error_msg += f"\n: {str(last_error)}"
        raise ValueError(error_msg)

    text = indent_code(text)

    #  def animate(self):
    match = re.search(r"def animate\(self\):", file_content)
    if match:
        start_pos = match.start()
        lines = file_content.split("\n")
        animate_line_idx = file_content[:start_pos].count("\n")

        #  animate
        # （4， def）（0）
        end_pos = None

        #  animate
        for i in range(animate_line_idx + 1, len(lines)):
            line = lines[i]
            stripped = line.lstrip()

            #
            if not stripped:
                continue

            #
            indent_level = len(line) - len(line.lstrip())

            # 0（），
            if indent_level == 0:
                #  animate
                for j in range(i - 1, animate_line_idx, -1):
                    if lines[j].strip():
                        # （）
                        line_start = sum(len(lines[k]) + 1 for k in range(j))
                        end_pos = line_start + len(lines[j])
                        break
                break

            # （4， def）
            if indent_level == 4 and stripped.startswith("def "):
                #
                line_start = sum(len(lines[k]) + 1 for k in range(i))
                end_pos = line_start
                break

        # ， animate
        # （0）
        if end_pos is None:
            for i in range(animate_line_idx + 1, len(lines)):
                line = lines[i]
                if line.strip() and len(line) - len(line.lstrip()) == 0:
                    # ，
                    for j in range(i - 1, animate_line_idx, -1):
                        if lines[j].strip():
                            prev_line_start = sum(len(lines[k]) + 1 for k in range(j))
                            end_pos = prev_line_start + len(lines[j])
                            break
                    break

            if end_pos is None:
                # ，
                #
                for j in range(len(lines) - 1, animate_line_idx, -1):
                    if lines[j].strip():
                        prev_line_start = sum(len(lines[k]) + 1 for k in range(j))
                        end_pos = prev_line_start + len(lines[j])
                        break

                if end_pos is None:
                    # ，
                    end_pos = len(file_content)

        #  animate
        new_content = file_content[:start_pos] + text + file_content[end_pos:]
    else:
        #  animate ， construct
        construct_match = re.search(
            r"def construct\(self\):.*?self\.animate\(\)", file_content, flags=re.DOTALL
        )
        if construct_match:
            #  construct  self.animate()
            animate_call_pos = file_content.find(
                "self.animate()", construct_match.end()
            )
            if animate_call_pos != -1:
                #  self.animate()
                new_content = (
                    file_content[:animate_call_pos]
                    + "\n"
                    + text
                    + "\n"
                    + file_content[animate_call_pos:]
                )
            else:
                #  construct
                new_content = file_content + "\n" + text
        else:
            # ，
            new_content = file_content + "\n" + text

    #  utf-8
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def indent_code(code, indent_level=4):
    # Split code into lines
    lines = code.split("\n")

    # Keep the function definition line intact and indent the rest of the lines
    indented_lines = [lines[0]]  # The first line (def line) is added without change

    for line in lines[1:]:
        # Indent each line after the first line
        indented_lines.append(" " * indent_level + line)

    return "\n".join(indented_lines)


def first_brace_content(text: str) -> str | None:
    m = regex.search(r"\{(?:[^{}]++|(?R))*\}", text)
    return m.group(0) if m else None


# def _load_json_dict(raw: str):
#     cleaned = re.sub(r"```(?:json)?|#.*", "", raw, flags=re.I | re.M).strip()
#     cleaned = first_brace_content(cleaned)
#     try:
#         return json.loads(cleaned)
#     except json.JSONDecodeError as e:
#         return False


def _remove_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"(?m)//.*?$|#.*?$", "", src)
    return src


def _sanitize_json(src: str) -> str:
    src = re.sub(r",\s*([}\]])", r"\1", src)
    src = re.sub(r"(?<!\\)'", '"', src)
    return src


def _extract_json_candidates(raw: str) -> List[str]:
    candidates = []

    # 1.  ```json ... ```
    for m in re.finditer(
        r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", raw, flags=re.S | re.I
    ):
        candidates.append(m.group(1))

    # 2.first {...}
    brace_match = re.search(r"\{.*?\}(?=\s*$|\s*[],}])", raw, flags=re.S)
    if brace_match:
        candidates.append(brace_match.group(0))

    # 3. first [...]
    brack_match = re.search(r"\[.*?\](?=\s*$|\s*[,}])", raw, flags=re.S)
    if brack_match:
        candidates.append(brack_match.group(0))

    # 4. all text
    candidates.append(raw.strip())
    return candidates


def _load_json_dict(raw: str) -> JSONType:
    """
    compatible with multiple conditions：
      1. original JSON
      2. double escaping JSON（ \\n \\u00b²）
      3. contains unescaped JSON metacharacters
      4. Python dict format (single quotes) - e.g., {'type': 'IMAGE', 'id': 'Fig. 5'}
      5. LaTeX formulas with backslashes (e.g., \mathcal, \alpha)
    """
    # 1. extract everything from  ```json ... ``` or ``` ... ```
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, flags=re.I)
    body = (m.group(1) if m else raw).strip()

    # 2. Try JSON parsing first
    try:
        return json.loads(body, strict=False)
    except json.JSONDecodeError:
        pass

    # 3. Fix LaTeX backslashes in string values (e.g., \mathcal -> \\mathcal)
    # This must be done early to prevent "Invalid \escape" errors
    try:

        def escape_latex_backslashes(match):
            # match.group(1) is the key part with opening quote
            # match.group(2) is the value content
            # match.group(3) is the closing quote
            key_part = match.group(1)
            value = match.group(2)
            closing = match.group(3)

            # Replace single backslashes with double backslashes, but avoid already-escaped ones
            # This handles LaTeX commands like \mathcal, \alpha, \text, etc.
            value_fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", value)
            return key_part + value_fixed + closing

        # Apply to all string values in JSON
        fixed_body = re.sub(
            r'("[^"]+"\s*:\s*")((?:[^"\\]|\\.)*?)(")', escape_latex_backslashes, body
        )
        if fixed_body != body:
            try:
                return json.loads(fixed_body, strict=False)
            except json.JSONDecodeError:
                pass
    except Exception:
        pass

    # 4. Try json5 (handles trailing commas, single quotes, etc.)
    if json5:
        try:
            return json5.loads(body)
        except Exception:
            pass

    # 5. Try demjson3 (handles missing commas, unescaped quotes)
    if demjson3:
        try:
            return demjson3.decode(body)
        except Exception:
            pass

    # 6. Try Python dict format (single quotes) using ast.literal_eval
    try:
        # Check if it looks like Python dict/list format (starts with { or [)
        if body.startswith("{") or body.startswith("["):
            # Try to parse as Python literal (handles single quotes)
            result = ast.literal_eval(body)
            # Convert to JSON-compatible format (dict/list)
            if isinstance(result, (dict, list)):
                return result
    except (ValueError, SyntaxError):
        pass

    # 7. Handling cases with unescaped quotes inside values
    # Heuristic: Look for "key": "value" where value ends with ", or "} or "]
    try:

        def escape_inner(match):
            # match.group(1) is "key": "
            # match.group(2) is content
            # match.group(3) is closing " followed by separator
            content = match.group(2)
            # Escape unescaped quotes in content
            content = re.sub(r'(?<!\\)"', r'\\"', content)
            return match.group(1) + content + match.group(3)

        # This regex tries to capture the value until the next quote that is followed by , } or ]
        fixed_body = re.sub(r'("[^"]+":\s*")([\s\S]*?)("\s*[,}\]])', escape_inner, body)
        if fixed_body != body:
            return json.loads(fixed_body, strict=False)
    except Exception:
        pass

    # 8. Fix missing commas between fields (e.g. "val" "key")
    try:
        # Insert comma between a closing quote and a following key
        fixed_body = re.sub(r'("\s*)\n(\s*")', r"\1,\n\2", body)
        if fixed_body != body:
            return json.loads(fixed_body, strict=False)
    except Exception:
        pass

    # 9. （GEMINI）
    try:
        #
        #  "key": "value with \"escaped\" quotes"
        fixed_body = re.sub(
            r'("(?:audio_content|prompt|source|style|scenario)":\s*")((?:[^"\\]|\\.)*)(")',
            lambda m: m.group(1) + m.group(2).replace(r"\"", "'") + m.group(3),
            body,
        )
        return json.loads(fixed_body, strict=False)
    except json.JSONDecodeError:
        pass

    # 10. Try converting single quotes to double quotes for Python dict format
    try:
        # Replace single quotes with double quotes, but be careful with strings
        # This is a simple approach: replace ' with " but handle escaped quotes
        fixed_body = body.replace("'", '"')
        return json.loads(fixed_body, strict=False)
    except json.JSONDecodeError:
        pass

    # 11. Last resort: try to fix with combined approaches
    try:
        # Apply LaTeX fix + escaped quote fix together
        fixed_body = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", body)
        fixed_body = re.sub(r'("\s*)\n(\s*")', r"\1,\n\2", fixed_body)
        return json.loads(fixed_body, strict=False)
    except json.JSONDecodeError as e_final:
        raise ValueError(
            f"Unable to parse any valid JSON object/array from input. Last error: {str(e_final)}"
        ) from e_final
