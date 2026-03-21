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
import fitz  # PyMuPDF
from PIL import Image
from pathlib import Path
from PIL import ImageDraw, ImageFont
import textwrap
import json
import re
import shutil


def get_specific_element(
    content_source, element_type, element_id, image_path, expected_caption=None
):
    """
    input

    :param content_source: （input）
    :param element_type: 'TABLE''IMAGE'
    :param element_id: ID（"Fig. 1""Extended Data Fig. 3""Table 1"）
    :param image_path:
    :param expected_caption: （，）
    """
    # Load content.json
    content_json_path = Path(content_source) / "content.json"
    if not content_json_path.exists():
        raise FileNotFoundError(f"Content JSON not found: {content_json_path}")

    with open(content_json_path, "r", encoding="utf-8") as f:
        content_data = json.load(f)

    def _normalize_id(id_str):
        """ID"""
        # ，
        normalized = re.sub(r"[^\w\s]", " ", str(id_str)).lower().strip()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    def _get_match_ratio_impl(caption, expected):
        """()"""
        if not expected or not caption:
            return 0.0
        caption_lower = caption.lower().strip()
        expected_lower = expected.lower().strip()
        caption_clean = re.sub(r"[^\w\s]", " ", caption_lower)
        expected_clean = re.sub(r"[^\w\s]", " ", expected_lower)
        expected_words = set(expected_clean.split())
        caption_words = set(caption_clean.split())
        if len(expected_words) > 0:
            return len(expected_words & caption_words) / len(expected_words)
        return 0.0

    def _caption_matches(caption, expected):
        """"""
        return _get_match_ratio_impl(caption, expected) > 0.6

    element_id_normalized = _normalize_id(element_id)

    if "table" in element_type.lower():
        tables = content_data.get("tables", [])
        print(f"[get_specific_element]  {len(tables)} ")

        # 1: ID
        for table in tables:
            table_id = table.get("id", "")
            if _normalize_id(table_id) == element_id_normalized:
                source_path = Path(content_source) / table["path"]
                if source_path.exists():
                    shutil.copy2(source_path, image_path)
                    print(f"[get_specific_element] [OK] ID: {table_id}")
                    return image_path

        # 2: expected_caption
        if expected_caption:
            print(f"[get_specific_element] : '{expected_caption[:60]}...'")
            best_ratio = 0.0
            best_table = None
            for table in tables:
                caption = table.get("caption", "")
                #
                if _caption_matches(caption, expected_caption):
                    #  ratio
                    ratio = _get_match_ratio_impl(caption, expected_caption)
                    if ratio > 0.6 and ratio > best_ratio:
                        best_ratio = ratio
                        best_table = table

            if best_table:
                source_path = Path(content_source) / best_table["path"]
                if source_path.exists():
                    shutil.copy2(source_path, image_path)
                    print(
                        f"[get_specific_element] [OK] : {best_table.get('id', '')} (: {best_ratio:.2f})"
                    )
                    return image_path

        # 3:
        def _get_id_info(id_str):
            """ID：S/Extended，"""
            norm = _normalize_id(id_str)
            "s" in norm.split() or "extended" in norm or "supp" in norm
            # ： S ， S1，re.findall  S1 ？
            # normalize s 1  s1。
            #  's' +  ， 's'

            # ： norm  's'  's' ， 'extended'
            #  'table 1'  s。 'table s1'  s。
            # （s），
            words = norm.split()
            has_s = (
                "s" in words
                or "extended" in words
                or "supp" in words
                or any(w.startswith("s") and w[1:].isdigit() for w in words)
            )

            nums = re.findall(r"\d+", norm)
            return has_s, nums

        req_has_s, req_nums = _get_id_info(element_id_normalized)

        for table in tables:
            table_id = table.get("id", "")
            cand_has_s, cand_nums = _get_id_info(table_id)

            # 1. supplementary
            if req_has_s != cand_has_s:
                continue

            # 2.  (ID  ID ，？)
            #   "Table 1a"， "Table 1"。  [1]， [1]。。
            #  "Table 1"， "Table 1"。。
            if req_nums and cand_nums:
                # （）
                if req_nums[0] == cand_nums[0]:
                    source_path = Path(content_source) / table["path"]
                    if source_path.exists():
                        shutil.copy2(source_path, image_path)
                        print(f"[get_specific_element] [OK] : {table_id}")
                        return image_path

        # ， None
        print(f"[get_specific_element]  {element_id}， General Video")
        return None
        # raise FileNotFoundError(f"Table {element_id} not found. Available tables: {[t.get('id') for t in tables]}")

    elif "image" in element_type.lower():
        figures = content_data.get("figures", [])
        print(f"[get_specific_element]  {len(figures)} ")

        # 1: ID
        for figure in figures:
            fig_id = figure.get("id", "")
            if _normalize_id(fig_id) == element_id_normalized:
                source_path = Path(content_source) / figure["path"]
                if source_path.exists():
                    shutil.copy2(source_path, image_path)
                    print(f"[get_specific_element] [OK] ID: {fig_id}")
                    return image_path

        # 2: expected_caption
        if expected_caption:
            print(f"[get_specific_element] : '{expected_caption[:60]}...'")
            best_ratio = 0.0
            best_figure = None
            for figure in figures:
                caption = figure.get("caption", "")
                if _caption_matches(caption, expected_caption):
                    ratio = _get_match_ratio_impl(caption, expected_caption)
                    if ratio > 0.6 and ratio > best_ratio:
                        best_ratio = ratio
                        best_figure = figure

            if best_figure:
                source_path = Path(content_source) / best_figure["path"]
                if source_path.exists():
                    shutil.copy2(source_path, image_path)
                    print(
                        f"[get_specific_element] [OK] : {best_figure.get('id', '')} (: {best_ratio:.2f})"
                    )
                    return image_path

        # 3:
        def _get_id_info(id_str):
            """ID：S/Extended，"""
            norm = _normalize_id(id_str)
            words = norm.split()
            #  S, Extended, Supp
            #  s1, s5  pattern
            has_s = (
                "s" in words
                or "extended" in words
                or "supp" in words
                or any(re.match(r"^s\d+$", w) for w in words)
            )
            nums = re.findall(r"\d+", norm)
            return has_s, nums

        req_has_s, req_nums = _get_id_info(element_id_normalized)

        for figure in figures:
            fig_id = figure.get("id", "")
            cand_has_s, cand_nums = _get_id_info(fig_id)

            # 1. supplementary  ( Fig. S1  Fig. 1)
            if req_has_s != cand_has_s:
                continue

            # 2.
            if req_nums and cand_nums:
                # （） ( Fig. 1a  Fig. 1)
                if req_nums[0] == cand_nums[0]:
                    # ：（，）
                    #  "Fig 1"  "Chart 1"，，。
                    #  figures  Figure。
                    source_path = Path(content_source) / figure["path"]
                    if source_path.exists():
                        shutil.copy2(source_path, image_path)
                        print(f"[get_specific_element] [OK] : {fig_id}")
                        return image_path

        # ， None
        print(f"[get_specific_element]  {element_id}， General Video")
        return None
        # raise FileNotFoundError(f"Image {element_id} not found. Available figures: {[f.get('id') for f in figures]}")

    return image_path


def create_ppt_style_image(image_path, description, output_path, width=800):
    temp_img = Image.new("RGB", (width, 10), (255, 255, 255))
    ImageDraw.Draw(temp_img)

    try:
        title_font = ImageFont.truetype("arial.ttf", 40)
        desc_font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        #
        title_font = ImageFont.load_default()
        title_font.size = 40
        desc_font = ImageFont.load_default()
        desc_font.size = 24

    # title_bbox = temp_draw.textbbox((0, 0), title, font=title_font)
    # title_height = title_bbox[3] - title_bbox[1]

    content_img = Image.open(image_path)
    content_img.thumbnail((width - 100, width - 100))  #

    char_width = desc_font.getlength("A")  #
    max_chars_per_line = int((width * 0.9) // char_width)  #
    wrapped_lines = textwrap.wrap(description, width=max_chars_per_line)

    line_height = int(desc_font.size * 1.2)
    desc_height = len(wrapped_lines) * line_height

    top_margin = 50
    spacing = 30
    total_height = (
        top_margin + spacing + content_img.height + spacing + desc_height + top_margin
    )
    width = int(total_height * 16 / 9)

    image = Image.new("RGB", (width, total_height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    # choosable with title
    # title_x = (width - (title_bbox[2] - title_bbox[0])) // 2
    # draw.text((title_x, top_margin), title, fill="black", font=title_font)

    img_y = top_margin + spacing
    img_x = (width - content_img.width) // 2
    image.paste(content_img, (img_x, img_y))

    desc_y = img_y + content_img.height + spacing
    for i, line in enumerate(wrapped_lines):
        line_bbox = draw.textbbox((0, 0), line, font=desc_font)
        line_width = line_bbox[2] - line_bbox[0]
        line_x = (width - line_width) // 2
        draw.text(
            (line_x, desc_y + i * line_height), line, fill="black", font=desc_font
        )

    image.save(output_path)
    return output_path


def crop_pdf_page(pdf_path, page_num, crop_coords, output_path=None, dpi=72):
    """
    crop_coords: [x_min, y_min, x_max, y_max] in pixels at given dpi
    """
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    scale = 72.0 / dpi
    x0, y0, x1, y1 = [c * scale for c in crop_coords]

    clip = fitz.Rect(x0, y0, x1, y1)
    page_rect = page.rect

    clip = clip & page_rect  #
    if clip.is_empty:
        raise ValueError(f"Crop box {crop_coords} is outside page {page_num}")

    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, clip=clip)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    if output_path:
        img.save(str(output_path))

    doc.close()
    return img if output_path is None else output_path


# pdf_path = "C:\\Users\\87719\\Desktop\\AgenticIR-main\\dataset\\ControlNet.pdf"
# page_index = 3  #  FIGURE 3  4 （ 0 ）
# coords = [(332.11, 81.50), (347.82, 81.50), (347.82, 97.22), (332.11, 97.22)]


# cropped_image = crop_pdf_page(pdf_path, page_index, coords)
# cropped_image.save("C:\\Users\\87719\\Desktop\\AgenticIR-main\\output\\output.png")

# cropped_image.show()
