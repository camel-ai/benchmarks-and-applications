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
