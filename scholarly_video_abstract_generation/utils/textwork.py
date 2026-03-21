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
    if isinstance(data_dict, list):  # 如果输入是字典组成的列表
        return " ".join(
            [
                " ".join([f"{key}: {value}" for key, value in data_dict.items()])
                for data_dict in data_dict
            ]
        )
    elif isinstance(data_dict, dict):  # 如果输入是单个字典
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
        # 如果当前条目不是表头，则添加到实际内容列表
        if "**" in entry["DESCRIPTION"]:
            pass
        else:
            actual_content.append(entry)

    return actual_content


def fix_json_string(input_str):
    input_str = input_str.replace("'", '"')  # 替换单引号为双引号

    input_str = re.sub(r'(?<=\w)"(?=\w)', r'\\"', input_str)  # 转义嵌套的双引号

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
    验证代码的语法正确性，特别是检查字符串完整性。
    改进版本：更准确地处理原始字符串和转义字符。

    Returns:
        tuple: (is_valid, error_message)
        - is_valid: bool, 代码是否有效
        - error_message: str, 如果无效，返回错误信息
    """
    if not code_str:
        return False, "代码为空"

    # 检查基本结构
    if not code_str.strip().startswith("def animate(self):"):
        return False, "代码必须以 'def animate(self):' 开头"

    if "self.wait(" not in code_str:
        return False, "代码必须包含 'self.wait(X)' 调用"

    # 改进的字符串完整性检查
    # 使用更准确的方法：逐字符分析，正确处理转义和原始字符串
    lines = code_str.split("\n")
    in_string = False
    string_char = None  # ' 或 " 或 """ 或 '''
    string_start_line = None
    is_raw_string = False  # 是否是原始字符串

    for i, line in enumerate(lines, 1):
        j = 0
        while j < len(line):
            # 检查原始字符串前缀（r" 或 r' 或 r""" 或 r'''）
            if not in_string:
                # 检查三重引号原始字符串（更长，优先检查）
                if j <= len(line) - 4:
                    if line[j : j + 4] in ['r"""', "r'''"]:
                        in_string = True
                        is_raw_string = True
                        string_char = line[j + 1 : j + 4]  # """ 或 '''
                        string_start_line = i
                        j += 4
                        continue
                # 检查单引号/双引号原始字符串
                if j <= len(line) - 2:
                    if line[j : j + 2] in ['r"', "r'"]:
                        in_string = True
                        is_raw_string = True
                        string_char = line[j + 1]  # " 或 '
                        string_start_line = i
                        j += 2
                        continue
                # 检查普通三重引号字符串
                if j <= len(line) - 3:
                    if line[j : j + 3] in ['"""', "'''"]:
                        in_string = True
                        is_raw_string = False
                        string_char = line[j : j + 3]
                        string_start_line = i
                        j += 3
                        continue
                # 检查普通单引号/双引号字符串
                if line[j] in ['"', "'"]:
                    in_string = True
                    is_raw_string = False
                    string_char = line[j]
                    string_start_line = i
                    j += 1
                    continue

            # 在字符串内部
            if in_string:
                # 处理转义字符（仅在非原始字符串中）
                if not is_raw_string and line[j] == "\\" and j < len(line) - 1:
                    # 跳过转义字符和下一个字符
                    j += 2
                    continue

                # 检查字符串结束
                if string_char in ['"""', "'''"]:
                    # 三重引号字符串
                    if j <= len(line) - 3 and line[j : j + 3] == string_char:
                        in_string = False
                        string_char = None
                        string_start_line = None
                        is_raw_string = False
                        j += 3
                        continue
                else:
                    # 单引号或双引号字符串
                    # 在原始字符串中，引号不会被转义
                    if line[j] == string_char:
                        # 检查是否是转义的引号（在非原始字符串中）
                        if not is_raw_string and j > 0 and line[j - 1] == "\\":
                            j += 1
                            continue
                        in_string = False
                        string_char = None
                        string_start_line = None
                        is_raw_string = False

            j += 1

    # 检查是否还有未闭合的字符串
    if in_string:
        return (
            False,
            f"第 {string_start_line} 行开始的字符串未闭合（可能是字符串被截断）",
        )

    # 尝试编译代码以检查语法
    try:
        compile(code_str, "<string>", "exec")
    except SyntaxError as e:
        error_msg = str(e)
        error_line = getattr(e, "lineno", "未知")
        error_text = getattr(e, "text", "")
        return (
            False,
            f"语法错误（第 {error_line} 行）：{error_msg}\n问题行内容：{error_text}",
        )
    except Exception as e:
        return False, f"代码验证失败：{str(e)}"

    return True, "代码有效"


def auto_fix_common_string_issues(code_str):
    """
    自动修复常见的字符串问题。

    Returns:
        tuple: (fixed_code, was_fixed)
        - fixed_code: 修复后的代码
        - was_fixed: 是否进行了修复
    """
    if not code_str:
        return code_str, False

    fixed_code = code_str
    was_fixed = False

    # 修复1: 修复被截断的 LaTeX 字符串（例如：r"g = 2     imes -> r"g = 2 \\times）
    # 查找未闭合的字符串模式
    lines = fixed_code.split("\n")
    fixed_lines = []

    for i, line in enumerate(lines):
        # 检查是否有未闭合的字符串（以 r" 或 r' 开头但没有闭合引号）
        # 查找 MathTex 调用中的字符串
        mathtex_match = re.search(r'MathTex\s*\(\s*(r?"[^"]*?)(?:\s*,\s*|\))', line)
        if mathtex_match:
            string_start = mathtex_match.group(1)
            # 如果字符串没有闭合引号，尝试修复
            if string_start.count('"') == 1:  # 只有一个引号，说明未闭合
                # 尝试找到应该闭合的位置（通常是行尾或下一个参数前）
                # 这里我们尝试添加闭合引号
                if not string_start.endswith('"'):
                    # 检查是否是 LaTeX 命令被截断
                    if "imes" in string_start or "rac" in string_start:
                        # 修复常见的 LaTeX 命令截断
                        fixed_string = string_start
                        fixed_string = re.sub(r"\s+imes\s*$", r" \\times", fixed_string)
                        fixed_string = re.sub(r"\s+rac\s*$", r" \\frac", fixed_string)
                        fixed_string = re.sub(r"\s+imes\s+", r" \\times ", fixed_string)
                        fixed_string = re.sub(r"\s+rac\s*\{", r" \\frac{", fixed_string)
                        # 如果还是没有闭合引号，添加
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
    从输入字符串中提取 animate 函数代码，移除所有 markdown 格式标记。
    改进版本：智能处理多行字符串，避免在字符串中间截断。
    """
    if not input_string:
        return input_string

    # 如果输入不是字符串，转换为字符串
    if not isinstance(input_string, str):
        input_string = str(input_string)

    # 首先移除 markdown 代码块标记（```python, ```, 等）
    # 移除开头的 ```python 或 ``` 标记
    input_string = re.sub(
        r"^```(?:python)?\s*\n?", "", input_string, flags=re.MULTILINE
    )
    # 移除结尾的 ``` 标记
    input_string = re.sub(r"\n?```\s*$", "", input_string, flags=re.MULTILINE)
    # 移除独立行的 ``` 标记（避免破坏字符串内容）
    input_string = re.sub(r"^\s*```\s*$", "", input_string, flags=re.MULTILINE)

    # 移除可能的 markdown 格式包装（如果整个代码被包装在代码块中）
    input_string = input_string.strip()

    # 移除可能的引号包装（如果整个代码被包装在字符串中）
    # 检查是否被三重引号包装
    if input_string.startswith('"""') and input_string.endswith('"""'):
        input_string = input_string[3:-3].strip()
    elif input_string.startswith("'''") and input_string.endswith("'''"):
        input_string = input_string[3:-3].strip()
    elif input_string.startswith('"') and input_string.endswith('"'):
        input_string = input_string[1:-1].strip()
    elif input_string.startswith("'") and input_string.endswith("'"):
        input_string = input_string[1:-1].strip()

    # 查找 def animate(self): 的位置
    animate_match = re.search(r"def animate\(self\):", input_string)
    if not animate_match:
        # 如果找不到，尝试直接返回（如果看起来像代码）
        cleaned = input_string.strip()
        if cleaned.startswith("def animate(self):"):
            return cleaned
        return input_string

    start_pos = animate_match.start()
    remaining = input_string[start_pos:]

    # 智能查找最后一个 self.wait(X)，确保不在字符串内部
    # 使用字符级分析，跟踪字符串状态
    lines = remaining.split("\n")
    in_string = False
    string_char = None
    is_raw_string = False

    last_wait_pos = -1  # 最后一个 self.wait 的字符位置（相对于 remaining）
    current_pos = 0

    for line_idx, line in enumerate(lines):
        j = 0
        while j < len(line):
            char_pos = current_pos + j

            # 检查字符串开始/结束（与 validate_code_syntax 相同的逻辑）
            if not in_string:
                # 检查原始字符串前缀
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
                # 在字符串内部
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

            # 如果不在字符串内部，检查是否是 self.wait(
            if not in_string:
                if j <= len(line) - 10 and line[j : j + 10] == "self.wait(":
                    # 找到 self.wait(，检查后面是否有数字
                    wait_match = re.search(r"self\.wait\(\s*\d+\s*\)", line[j:])
                    if wait_match:
                        last_wait_pos = char_pos + wait_match.end()

            j += 1

        current_pos += len(line) + 1  # +1 for newline

    # 如果找到了 self.wait，提取到该位置
    if last_wait_pos > 0:
        code = remaining[:last_wait_pos]
    else:
        # 如果没找到，返回整个 remaining
        code = remaining

    # 再次清理：移除可能的 markdown 标记
    code = re.sub(r"^```(?:python)?\s*\n?", "", code, flags=re.MULTILINE)
    code = re.sub(r"\n?```\s*$", "", code, flags=re.MULTILINE)

    return code.strip()


def replace_animate(file_path, text):
    # 尝试多种编码方式读取文件，优先使用 utf-8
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
        error_msg = f"无法使用任何编码 ({', '.join(encodings)}) 读取文件: {file_path}"
        if last_error:
            error_msg += f"\n最后尝试的编码错误: {str(last_error)}"
        raise ValueError(error_msg)

    text = indent_code(text)

    # 找到 def animate(self): 的位置
    match = re.search(r"def animate\(self\):", file_content)
    if match:
        start_pos = match.start()
        lines = file_content.split("\n")
        animate_line_idx = file_content[:start_pos].count("\n")

        # 找到 animate 方法结束的位置
        # 查找下一个类内方法（缩进4个空格，且是 def）或类的结束（缩进0个空格）
        end_pos = None

        # 从 animate 方法的下一行开始查找
        for i in range(animate_line_idx + 1, len(lines)):
            line = lines[i]
            stripped = line.lstrip()

            # 跳过空行
            if not stripped:
                continue

            # 计算当前行的缩进级别
            indent_level = len(line) - len(line.lstrip())

            # 如果遇到缩进为0的行（类外内容），说明类已经结束
            if indent_level == 0:
                # 找到上一个非空行的末尾作为 animate 方法的结束位置
                for j in range(i - 1, animate_line_idx, -1):
                    if lines[j].strip():
                        # 计算这一行结束的位置（包括换行符）
                        line_start = sum(len(lines[k]) + 1 for k in range(j))
                        end_pos = line_start + len(lines[j])
                        break
                break

            # 如果遇到下一个类内方法（缩进4个空格，且是 def）
            if indent_level == 4 and stripped.startswith("def "):
                # 找到这个方法的开始位置
                line_start = sum(len(lines[k]) + 1 for k in range(i))
                end_pos = line_start
                break

        # 如果没找到结束位置，说明 animate 是类的最后一个方法
        # 找到类的结束位置（下一个缩进为0的行或文件末尾）
        if end_pos is None:
            for i in range(animate_line_idx + 1, len(lines)):
                line = lines[i]
                if line.strip() and len(line) - len(line.lstrip()) == 0:
                    # 这是类外的内容，找到上一个非空行的末尾
                    for j in range(i - 1, animate_line_idx, -1):
                        if lines[j].strip():
                            prev_line_start = sum(len(lines[k]) + 1 for k in range(j))
                            end_pos = prev_line_start + len(lines[j])
                            break
                    break

            if end_pos is None:
                # 如果还是没找到，说明文件末尾就是类的结束
                # 找到最后一个非空行的末尾
                for j in range(len(lines) - 1, animate_line_idx, -1):
                    if lines[j].strip():
                        prev_line_start = sum(len(lines[k]) + 1 for k in range(j))
                        end_pos = prev_line_start + len(lines[j])
                        break

                if end_pos is None:
                    # 如果还是没找到，使用文件末尾
                    end_pos = len(file_content)

        # 替换 animate 方法
        new_content = file_content[:start_pos] + text + file_content[end_pos:]
    else:
        # 如果找不到 animate 函数，尝试在 construct 方法后添加
        construct_match = re.search(
            r"def construct\(self\):.*?self\.animate\(\)", file_content, flags=re.DOTALL
        )
        if construct_match:
            # 在 construct 方法中找到 self.animate() 的位置
            animate_call_pos = file_content.find(
                "self.animate()", construct_match.end()
            )
            if animate_call_pos != -1:
                # 在 self.animate() 调用之前插入新函数
                new_content = (
                    file_content[:animate_call_pos]
                    + "\n"
                    + text
                    + "\n"
                    + file_content[animate_call_pos:]
                )
            else:
                # 在 construct 方法后添加
                new_content = file_content + "\n" + text
        else:
            # 如果都找不到，在文件末尾添加
            new_content = file_content + "\n" + text

    # 使用 utf-8 编码写入文件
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

    # 9. 处理转义双引号的问题（GEMINI常见错误）
    try:
        # 将字段值内的转义双引号替换为单引号
        # 匹配 "key": "value with \"escaped\" quotes"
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
