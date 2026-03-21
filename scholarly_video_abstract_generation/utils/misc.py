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
from pathlib import Path
from base64 import b64encode
from typing import Union
import base64
import os
import requests
from tqdm import tqdm


def encode_img(img_path: Union[Path, str]) -> str:
    """Encodes image to base64.

    Args:
        img_path: Can be a file path (Path or str) or a PIL.Image object

    Returns:
        Base64 encoded image string with data URI prefix
    """
    from PIL import Image as PILImage
    import io

    # If it's a PIL Image object, convert it to base64
    if isinstance(img_path, PILImage.Image):
        img_byte_arr = io.BytesIO()
        img_path.save(img_byte_arr, format="JPEG")
        img_byte_arr.seek(0)
        b64code = b64encode(img_byte_arr.read()).decode()
        return f"data:image/jpeg;base64,{b64code}"

    # Otherwise, treat it as a file path
    with open(img_path, "rb") as img_file:
        b64code = b64encode(img_file.read()).decode()
        return f"data:image/jpeg;base64,{b64code}"


def encode_pdf(pdf_path: Union[Path, str]) -> str:
    with open(pdf_path, "rb") as doc_file:
        doc_data = base64.standard_b64encode(doc_file.read()).decode("utf-8")
        return doc_data


def sorted_glob(dir_path: Path, pattern: str = "*") -> list[Path]:
    assert dir_path.is_dir(), f"{dir_path} is not a directory."
    return sorted(list(dir_path.glob(pattern)))


def sorted_rglob(dir_path: Path, pattern: str = "*") -> list[Path]:
    assert dir_path.is_dir(), f"{dir_path} is not a directory."
    return sorted(list(dir_path.rglob(pattern)))


def download_file(url: str, local_path: Path, chunk_size: int = 8192) -> Path:
    # if os.path.exists(local_path):
    #     return local_path
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)  # 自动创建目录

    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with (
            open(local_path, "wb") as f,
            tqdm(
                desc=local_path.name,
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar,
        ):
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return local_path


def name_to_pdb_ids(name: str) -> list[str]:
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    payload = {
        "query": {
            "type": "terminal",
            "service": "full_text",
            "parameters": {"value": name},
        },
        "return_type": "entry",
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        r.raise_for_status()
        return [hit["identifier"] for hit in r.json().get("result_set", [])]
    except Exception as e:
        print(f"[WARN] 检索失败：{e}")
        return []


def download_pdb(pdb_id: str, dest_file: str) -> str | bool:
    if os.path.exists(dest_file):
        print(f"[SKIP] {dest_file} already exists")
        return dest_file

    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        with requests.get(url, stream=True, timeout=15) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(dest_file, "wb") as f,
                tqdm(
                    desc=f"{pdb_id}.pdb",
                    total=total,
                    unit="B",
                    unit_scale=True,
                    disable=total == 0,
                ) as bar,
            ):
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
        return dest_file
    except Exception as e:
        print(f"[ERROR] Failed to download {pdb_id}: {e}")
        return False


# 示例
if __name__ == "__main__":
    name = "Q192T"
    ids = name_to_pdb_ids(name)
    print("PDB ID(s):", ids)
