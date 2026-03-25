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
"""
Search utilities for Deep Research.

Provides a Jina-based web search tool used by both Version 1 and Version 2
of the multi-agent pipeline.
"""

from datetime import datetime
from typing import Dict

import requests

from config import JINA_API_KEY


def search_jina_simple(query: str, max_length: int = 3000) -> str:
    r"""Execute a web search via Jina and return plain text.

    Used by **Version 1** (simple pipeline).

    Args:
        query: The search query string.
        max_length: Maximum character length of the returned text.

    Returns:
        A string containing the search results or an error message.
    """
    try:
        url = f"https://s.jina.ai/{query}"
        headers = {
            "Authorization": f"Bearer {JINA_API_KEY}",
            "X-Return-Format": "text",
        }
        response = requests.get(url, headers=headers, timeout=30)

        if response.status_code == 200:
            result = response.text[:max_length]
            return f"Search results for '{query}':\n\n{result}"
        else:
            return f"Search failed with status code: {response.status_code}"
    except Exception as e:
        return f"Search error: {str(e)}"


def search_jina_structured(query: str, max_length: int = 8000) -> Dict[str, str]:
    r"""Execute a web search via Jina and return a structured dict.

    Used by **Version 2** (improved pipeline) to track metadata such as
    query, status, and timestamp for every search round.

    Args:
        query: The search query string.
        max_length: Maximum character length of the returned content.

    Returns:
        A dict with keys ``query``, ``content``, ``status``, ``timestamp``.
    """
    try:
        url = f"https://s.jina.ai/{query}"
        headers = {
            "Authorization": f"Bearer {JINA_API_KEY}",
            "X-Return-Format": "text",
        }
        response = requests.get(url, headers=headers, timeout=30)

        if response.status_code == 200:
            result = response.text[:max_length]
            return {
                "query": query,
                "content": result,
                "status": "success",
                "timestamp": datetime.now().isoformat(),
            }
        else:
            return {
                "query": query,
                "content": (f"Search failed with status code: {response.status_code}"),
                "status": "error",
                "timestamp": datetime.now().isoformat(),
            }
    except Exception as e:
        return {
            "query": query,
            "content": f"Search error: {str(e)}",
            "status": "error",
            "timestamp": datetime.now().isoformat(),
        }
