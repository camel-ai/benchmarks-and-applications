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
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# codespell:ignore ure
"""Nature Article Crawler - Force PNG format"""

import re
import json
import time
import requests
from pathlib import Path
from typing import Dict, List, Tuple
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw, ImageFont
import textwrap
import copy


# --- Utility Function ---
def clean_title_for_directory(title: str) -> str:
    """Clean title for use as a directory name."""
    cleaned = re.sub(r"[^\w\s-]", "", title)
    cleaned = re.sub(r"[-\s]+", "_", cleaned)
    if len(cleaned) > 100:
        cleaned = cleaned[:100]
    return cleaned.strip("_")


class NatureCrawler:
    def __init__(self, article_url: str, output_dir: Path):
        self.article_url = article_url
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.output_dir
        self.content_json_path = self.output_dir / "content.json"

        self.headers = {
            "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
            "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
            "Accept-Encoding": "gzip, deflate, br, zstd",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Cache-Control": "max-age=0",
        }

        # 图片下载专用的headers（浏览器请求图片时会使用不同的Accept）
        self.image_headers = {
            "user-agent": self.headers["user-agent"],
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            "Accept-Language": self.headers["Accept-Language"],
            "Accept-Encoding": self.headers["Accept-Encoding"],
            "Connection": "keep-alive",
            "Referer": self.article_url,  # 添加Referer，表明是从文章页面跳转来的
            "Sec-Fetch-Dest": "image",
            "Sec-Fetch-Mode": "no-cors",
            "Sec-Fetch-Site": "cross-site",
        }

    def _get_page_content(self) -> BeautifulSoup:
        try:
            print(f"Fetching URL: {self.article_url}")
            response = requests.get(self.article_url, headers=self.headers, timeout=30)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to fetch page: {e}")

    def _clean_text(self, tag) -> str:
        if not tag:
            return ""
        tag_clone = copy.copy(tag)
        for sup in tag_clone.find_all("sup"):
            sup.extract()
        return tag_clone.get_text(strip=True)

    def _clean_url(self, url: str) -> str:
        if url and url.startswith("//"):
            return "https:" + url
        return url

    def _sanitize_filename(self, short_id: str, url: str) -> str:
        """
        Generate short filename based ONLY on the ID and Force .png extension.
        Input: "Fig. 1" -> Output: "Fig_1.png"
        Input: "Extended Data Fig. 1" -> Output: "Extended_Data_Fig_1.png"
        """
        # Remove dots (Fig. 1 -> Fig 1)
        safe_id = short_id.replace(".", "")
        # Replace spaces/hyphens with underscore (Fig 1 -> Fig_1)
        safe_id = re.sub(r"[-\s]+", "_", safe_id)
        # Clean any other special chars
        safe_id = re.sub(r"[^\w_]", "", safe_id)

        # FORCE PNG extension regardless of source URL
        return f"{safe_id}.png"

    def _parse_id_and_caption(self, raw_text: str) -> Tuple[str, str]:
        """
        Splits full text into ID and Caption.
        """
        pattern = r"^((?:Extended\s+Data\s+)?Fig(?:u" r"re)?\.?\s*\d+)"

        match = re.match(pattern, raw_text, re.IGNORECASE)
        if match:
            fig_id = match.group(1).strip()
            caption = raw_text[len(fig_id) :].strip()
            caption = re.sub(r"^[:\-\s]+", "", caption)

            # Normalize ID format
            if "extended" in fig_id.lower():
                num_match = re.search(r"\d+", fig_id)
                num = num_match.group(0) if num_match else ""
                fig_id = f"Extended Data Fig. {num}"
            else:
                num_match = re.search(r"\d+", fig_id)
                num = num_match.group(0) if num_match else ""
                fig_id = f"Fig. {num}"

            return fig_id, caption

        return raw_text, ""

    def extract_metadata(self, soup: BeautifulSoup) -> Dict:
        title_tag = soup.find("h1", class_="c-article-title")
        title = title_tag.get_text(strip=True) if title_tag else "Untitled_Article"

        authors = []
        authors_div = soup.find("ul", {"class": "c-article-author-list"})
        if authors_div:
            authors_list = authors_div.find_all(
                "li", {"class": "c-article-author-list__item"}
            )
            for author in authors_list:
                a_tag = author.find("a", {"data-test": "author-name"})
                if a_tag:
                    authors.append(a_tag.get_text(strip=True))

        return {"title": title, "authors": authors}

    def extract_text_content(self, soup: BeautifulSoup) -> Dict[str, str]:
        full_article_parts = []
        abstract_text_clean = ""

        abstract_div = soup.find("div", {"id": "Abs1-content"})
        if abstract_div:
            abstract_p = abstract_div.find("p")
            if abstract_p:
                abstract_text_clean = self._clean_text(abstract_p)
                full_article_parts.append("Abstract\n")
                full_article_parts.append(abstract_text_clean + "\n")

        main_content_div = soup.find("div", class_="main-content")
        if main_content_div:
            content_tags = main_content_div.find_all(["h2", "h3", "h4", "p"])
            for tag in content_tags:
                if tag.find_parent("figure") or tag.find_parent("table"):
                    continue

                text = self._clean_text(tag)
                if text:
                    if tag.name.startswith("h"):
                        full_article_parts.append(f"\n{text}\n")
                    elif tag.name == "p":
                        full_article_parts.append(text + "\n")

        return {
            "abstract": abstract_text_clean,
            "full_text": "".join(full_article_parts),
        }

    def extract_figures(self, soup: BeautifulSoup) -> List[Dict]:
        extracted_figures_data = []

        # --- 1. Standard Figures ---
        main_figures = soup.find_all("div", id=lambda x: x and x.startswith("figure-"))
        for fig_container in main_figures:
            img_tag = fig_container.find("img")
            if not img_tag:
                continue
            img_url = self._clean_url(img_tag.get("src"))

            title_elem = fig_container.find(class_="c-article-figure__title")
            raw_full_text = ""

            if title_elem:
                raw_full_text = self._clean_text(title_elem)
            else:
                b_tag = fig_container.find("b")
                if b_tag and "Fig" in b_tag.get_text():
                    raw_full_text = self._clean_text(b_tag)
                    desc_div = fig_container.find(
                        class_="c-article-section__figure-description"
                    )
                    if desc_div:
                        desc_text = self._clean_text(desc_div)
                        raw_full_text += " " + desc_text

            fig_id, caption = self._parse_id_and_caption(raw_full_text)

            if not caption:
                desc_div = fig_container.find(
                    class_="c-article-section__figure-description"
                )
                if desc_div:
                    caption = self._clean_text(desc_div)

            extracted_figures_data.append(
                {"id": fig_id, "caption": caption, "url": img_url, "type": "main"}
            )

        # --- 2. Extended Data ---
        extended_fig_items = soup.find_all(
            "div", class_=re.compile("c-article-supplementary__item")
        )
        for item in extended_fig_items:
            link_tag = item.find("a", attrs={"data-supp-info-image": True})
            desc_container = item.find(
                "div", class_="c-article-supplementary__description"
            )
            title_tag = item.find("h3", class_="c-article-supplementary__title")

            if link_tag and desc_container:
                raw_header_text = ""
                if title_tag:
                    raw_header_text = self._clean_text(title_tag)
                else:
                    raw_header_text = self._clean_text(link_tag)

                raw_header_text = raw_header_text.split("View in article")[0].strip()
                fig_id, short_caption = self._parse_id_and_caption(raw_header_text)

                long_caption = ""
                desc_p = desc_container.find("p")
                if desc_p:
                    long_caption = self._clean_text(desc_p)

                final_caption = ""
                if long_caption:
                    if short_caption and short_caption not in long_caption:
                        final_caption = f"{short_caption} {long_caption}"
                    else:
                        final_caption = long_caption
                else:
                    final_caption = short_caption

                img_url = self._clean_url(link_tag.get("data-supp-info-image"))

                if re.search(r"\.(jpg|jpeg|png|gif|webp)$", img_url, re.IGNORECASE):
                    extracted_figures_data.append(
                        {
                            "id": fig_id,
                            "caption": final_caption,
                            "url": img_url,
                            "type": "extended",
                        }
                    )

        # --- Download and Stitch ---
        final_figures_list = []
        print(f"Found {len(extracted_figures_data)} figures. Processing...")

        for idx, fig_data in enumerate(extracted_figures_data):
            # Generate .png filename
            filename = self._sanitize_filename(fig_data["id"], fig_data["url"])
            local_path = self.images_dir / filename
            temp_path = self.images_dir / f"temp_{filename}"

            print(
                f"[{idx + 1}/{len(extracted_figures_data)}] Downloading: {fig_data['id']} -> {filename}"
            )

            try:
                response = requests.get(
                    fig_data["url"], headers=self.image_headers, stream=True, timeout=30
                )
                response.raise_for_status()

                # Save temporary file
                with open(temp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

                # Stitch and save as PNG (Pillow handles conversion based on local_path extension)
                try:
                    self._create_figure_with_caption(
                        temp_path, fig_data["id"], fig_data["caption"], local_path
                    )
                    if temp_path.exists():
                        temp_path.unlink()
                except Exception as e:
                    print(
                        f"  Warning: Caption stitching failed ({e}). Keeping original."
                    )
                    if temp_path.exists():
                        temp_path.rename(local_path)

                final_figures_list.append(
                    {
                        "id": fig_data["id"],
                        "type": fig_data["type"],
                        "caption": fig_data["caption"],
                        "path": filename,
                    }
                )

                time.sleep(1)

            except Exception as e:
                print(f"  Error processing figure {fig_data['id']}: {e}")

        return final_figures_list

    def _create_figure_with_caption(
        self,
        image_path: Path,
        fig_id: str,
        caption: str,
        output_path: Path,
        target_width: int = 1280,
    ):
        try:
            img = Image.open(image_path)
            # Ensure image is RGB mode (to support saving as PNG/JPG without transparency issues if converting)
            if img.mode != "RGB":
                img = img.convert("RGB")

            if img.width != target_width:
                ratio = target_width / img.width
                new_height = int(img.height * ratio)
                img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)

            full_caption_text = f"{fig_id}: {caption}" if caption else fig_id

            font_size = max(16, min(24, target_width // 50))
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except IOError:
                font = ImageFont.load_default()

            margin = int(target_width * 0.05)
            text_width = target_width - 2 * margin

            avg_char_width = (
                10 if font == ImageFont.load_default() else font.getlength("A")
            )
            max_chars_per_line = int(text_width / avg_char_width)
            wrapped_lines = textwrap.wrap(full_caption_text, width=max_chars_per_line)

            line_height = int(font_size * 1.5)
            text_height = len(wrapped_lines) * line_height

            top_margin = 20
            bottom_margin = 30
            spacing = 20

            total_height = (
                img.height + spacing + text_height + top_margin + bottom_margin
            )
            final_image = Image.new(
                "RGB", (target_width, total_height), (255, 255, 255)
            )
            final_image.paste(img, (0, top_margin))

            draw = ImageDraw.Draw(final_image)
            text_y = top_margin + img.height + spacing

            for i, line in enumerate(wrapped_lines):
                draw.text(
                    (margin, text_y + i * line_height), line, fill="black", font=font
                )

            # Save final image (format inferred from output_path extension, which is .png)
            final_image.save(output_path, quality=95)
        except Exception as e:
            raise Exception(f"Image processing error: {e}")

    def extract_all(self) -> Dict:
        print(f"[NatureCrawler] Processing: {self.article_url}")

        soup = self._get_page_content()
        meta = self.extract_metadata(soup)
        content = self.extract_text_content(soup)
        figures = self.extract_figures(soup)

        result = {
            "url": self.article_url,
            "title": meta["title"],
            "authors": meta["authors"],
            "content": content["full_text"],
            "figures": figures,
            "tables": [],
        }

        with open(self.content_json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"  Saved JSON to: {self.content_json_path}")
        return result

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


if __name__ == "__main__":
    pass
