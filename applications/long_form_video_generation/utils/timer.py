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
import time
from functools import wraps


class Timer:
    def __init__(
        self,
        prefix: str = "Start at {start_time}",
        postfix: str = "End at {end_time}, took {duration} seconds.",
    ):
        self.prefix = prefix
        self.format = format
        self.postfix = postfix

    def __call__(
        self,
        func,
    ):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            prefix = self.prefix.replace(
                "{start_time}",
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time)),
            )
            print(prefix)

            result = await func(*args, **kwargs)

            end_time = time.time()
            duration = end_time - start_time
            postfix = self.postfix.replace(
                "{end_time}",
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time)),
            ).replace("{duration}", f"{duration:.2f}")
            print(postfix)

            return result

        return wrapper

    def __enter__(self):
        self.start_time = time.time()
        prefix = self.prefix.replace(
            "{start_time}",
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.start_time)),
        )
        print(prefix)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            return False

        end_time = time.time()
        duration = end_time - self.start_time
        postfix = self.postfix.replace(
            "{end_time}", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time))
        ).replace("{duration}", f"{duration:.2f}")
        print(postfix)
        return False


if __name__ == "__main__":
    with Timer(
        prefix="Begin timing at {start_time}",
        postfix="Finished at {end_time}",
    ):
        time.sleep(1)

    @Timer()
    def test_sleep():
        time.sleep(1)

    test_sleep()
