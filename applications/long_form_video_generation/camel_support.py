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
from __future__ import annotations

from typing import Any, Mapping, Sequence, Union

from langchain.chat_models.base import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    pieces.append(text)
        return "".join(pieces)
    return str(content)


async def ainvoke_chat_model(
    chat_model: BaseChatModel,
    messages: Sequence[Union[BaseMessage, tuple[str, str]]],
) -> AIMessage:
    response = await chat_model.ainvoke(messages)
    if isinstance(response, AIMessage):
        return response
    if isinstance(response, BaseMessage):
        return AIMessage(
            content=response.content,
            additional_kwargs=getattr(response, "additional_kwargs", {}),
            response_metadata=getattr(response, "response_metadata", {}),
        )
    if isinstance(response, dict):
        return AIMessage(content=_extract_text_from_content(response.get("content")))
    return AIMessage(content=str(response))


async def ainvoke_with_parser(
    chat_model: BaseChatModel,
    parser: BaseOutputParser[Any],
    messages: Sequence[Union[BaseMessage, tuple[str, str]]],
) -> Any:
    response = await ainvoke_chat_model(chat_model, messages)
    content = _extract_text_from_content(response.content)
    return parser.parse(content)


async def ainvoke_prompt_chain(
    prompt: ChatPromptTemplate,
    chat_model: BaseChatModel,
    parser: BaseOutputParser[Any],
    input_dict: Mapping[str, Any],
) -> Any:
    chain: RunnableSequence = prompt | chat_model | parser
    return await chain.ainvoke(input_dict)
