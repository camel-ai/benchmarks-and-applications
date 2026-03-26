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
import requests
from typing import Any, Dict, List


class RetrieverClient:
    def __init__(self, url: str, timeout: int = 120):
        self.url = url
        self.timeout = timeout
        self._sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=64,
            pool_maxsize=64,
            max_retries=1,
        )
        self._sess.mount("http://", adapter)
        self._sess.mount("https://", adapter)

    def call_batch(
        self,
        queries: List[str],
        topk: int = 20,
    ) -> List[List[Dict[str, Any]]]:
        payload = {
            "queries": queries,
            "topk": int(topk),
            "return_scores": True,
        }
        resp = self._sess.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["result"]
