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
from pathlib import Path
from PIL import Image
import logging
import json
import random
from typing import Optional, List
import re
import os
from llms import AgentFactory, PaperRAGSystem, HighPlanItem, LowPlanDetail
from llms.toolkits import (
    VideoGenerationToolkit,
    AudioGenerationToolkit,
    ImageGenerationToolkit,
    MathVisualizationToolkit,
    VideoEvaluationToolkit,
)
from . import prompts
from utils.slides import create_ppt_style_image, get_specific_element
from utils.logger import get_logger
from utils.custom_types import Degradation, Level, Subtask
from utils.textwork import (
    merge_dict_keys_values,
    classify_response,
    extract_code,
    replace_animate,
    extract_dict,
    extract_list_from_text,
    _load_json_dict,
    validate_code_syntax,
)
from utils.videowork import (
    extract_key_frames,
    merge_video_audio,
    image_to_images,
    image_to_video,
    concatenate_videos,
)
from tools import Qwentts, Sora, NanoBanana

try:
    from tools.openai_tts import OpenAITTS

    OPENAI_TTS_AVAILABLE = True
except ImportError:
    OPENAI_TTS_AVAILABLE = False
from utils.misc import download_file, name_to_pdb_ids, download_pdb
from utils.mol import generate_mol_animation
from datetime import datetime


class Preacher:
    """
    Args:
        input_path (Path): Path to the input image.
        output_dir (Path): Path to the output directory, in which a directory will be created.
        llm_config_path (Path, optional): Path to the config file of LLM. Defaults to Path("config.yml").
        plan_by (str, optional): The method of degradation evaluation, "depictqa" or "gpt4v". Defaults to "depictqa".
        with_retrieval (bool, optional): Whether to schedule with retrieval. Defaults to True.
        schedule_example_path (Path | None, optional): Path to the example hub. Defaults to Path( "memory/schedule_example.json").
        with_reflection (bool, optional): Whether to reflect on the results of tools. Defaults to True.
        eval_by (str, optional): The method of reflection on results of tools, "depictqa" or "gpt4v". Defaults to "depictqa".
        with_rollback (bool, optional): Whether to roll back when failing in one subtask. Defaults to True.
        silent (bool, optional): Whether to suppress the console output. Defaults to False.
    """

    def __init__(
        self,
        input_path: Path,
        output_dir: Path,
        llm_config_path: Path,
        plan_by: str,
        eval_by: str,
        art_work: str,
        with_example: bool = True,
        schedule_example_path: Optional[Path] = Path("memory/schedule_example.json"),
        with_reflection: bool = True,
        with_rollback: bool = True,
        silent: bool = False,
        max_high_plan_iteration: int = 5,
        max_low_plan_iteration: int = 10,
        max_generate_iteration: int = 1,
        general_video_work: str = "sora",
        captioning_work: str = "nano-banana",
        slides_work: str = "xinghuo",
        audio_work: str = "qwentts",
    ) -> None:
        # paths
        self.content_source = input_path  # Path to article directory in input/
        self.low_plan_order = [
            "style",
            "audio_content",
            "source",
            "prompt",
            "scenario",
            "time_cost",
        ]
        self._prepare_dir(input_path, output_dir)

        # load content from input directory (text + images)
        self._load_content_from_input()

        # config
        self._config(
            plan_by,
            with_example,
            with_reflection,
            eval_by,
            with_rollback,
            max_high_plan_iteration,
            max_low_plan_iteration,
            max_generate_iteration,
            art_work,
            general_video_work,
            captioning_work,
            slides_work,
            audio_work,
        )
        # components
        self._create_components(llm_config_path, schedule_example_path, silent)
        # constants
        self._set_constants()

    def _config(
        self,
        plan_by: str,
        with_example: bool,
        with_reflection: bool,
        eval_by: str,
        with_rollback: bool,
        max_low_plan_iteration: int,
        max_high_plan_iteration: int,
        max_generate_iteration: int,
        art_work: str,
        general_video_tool: str,
        captioning_tool: str,
        slides_tool: str,
        audio_tool: str,
    ) -> None:
        # assert plan_by in {"GPT4_AZ", "GEMINI"}
        self.plan_by = plan_by
        self.with_example = with_example

        self.eval_by = eval_by
        # assert eval_by in {"GPT4_AZ", "GEMINI"}
        self.art_work = art_work
        self.with_reflection = with_reflection

        self.with_rollback = with_rollback
        self.max_high_plan_iteration = max_high_plan_iteration
        self.max_low_plan_iteration = max_low_plan_iteration

        self.general_video_tool = general_video_tool
        self.captioning_tool = captioning_tool
        self.slides_tool = slides_tool
        self.audio_tool = audio_tool
        self.max_generate_iteration = max_generate_iteration

    def _create_components(
        self,
        llm_config_path: Path,
        schedule_example_path: Optional[Path],
        silent: bool,
    ) -> None:
        # logger
        self.qa_logger = get_logger(
            logger_name="QA",
            log_file=self.qa_path,
            console_log_level=logging.WARNING,
            file_format_str="%(message)s",
            silent=silent,
        )
        workflow_format_str = "%(asctime)s - %(levelname)s\n%(message)s\n"
        self.workflow_logger: logging.Logger = get_logger(
            logger_name="Workflow",
            log_file=self.workflow_path,
            console_format_str=workflow_format_str,
            file_format_str=workflow_format_str,
            silent=silent,
        )

        # 创建 CAMEL Agent Factory
        self.agent_factory = AgentFactory(
            config_path=llm_config_path,
            logger=self.qa_logger,
        )

        # 创建 Planner Agent（不使用记忆，每次独立调用）
        self.planner = self.agent_factory.create_agent(
            name="planner",
            model_name=self.plan_by,
            system_message=prompts.system_message,
            use_memory=False,
        )

        # 创建 Task Agent（用于任务分解）
        self.task_agent = self.agent_factory.create_task_agent(
            name="task_agent",
            model_name=self.plan_by,
            system_message="You are a professional video content planner, skilled at breaking down complex tasks into executable subtasks.",
            use_memory=False,
        )

        # 创建 Evaluator Agent（使用 CriticAgent，不使用记忆，每次独立评估）
        self.evaluator = self.agent_factory.create_critic_agent(
            name="evaluator",
            model_name=self.eval_by,
            system_message=prompts.system_message,
            use_memory=False,
        )

        # 创建 Art Agent（不使用记忆）
        self.art_agent = self.agent_factory.create_agent(
            name="art_agent",
            model_name=self.art_work,
            system_message=prompts.system_message,
            use_memory=False,
        )

        # 创建 ToolSelector Agent，用于动态选择最佳工具
        self.tool_selector_agent = self.agent_factory.create_tool_selector_agent(
            name="tool_selector",
            model_name=self.plan_by,
            system_message="You are an intelligent tool selection expert, skilled at choosing the best tool combination based on task requirements. Please consider factors like tool capabilities, performance, cost, and latency to select the most appropriate toolchain for each task.",
            use_memory=False,
        )

        # ==================== 初始化原有工具（保留作为备用） ====================
        self.workflow_logger.info("初始化原有工具（备用）...")
        if self.audio_tool == "qwentts":
            self.audio_tool_legacy = Qwentts(config_path=llm_config_path)

        # 初始化 OpenAI TTS 作为最终 fallback
        if OPENAI_TTS_AVAILABLE:
            try:
                import yaml

                with open(llm_config_path, "r") as f:
                    config = yaml.safe_load(f)
                if "openai-tts" in config:
                    self.openai_tts = OpenAITTS(
                        api_key=config["openai-tts"]["API_KEY"],
                        base_url=config["openai-tts"].get(
                            "BASE_URL", "https://api.openai.com/v1"
                        ),
                    )
                    self.openai_tts.voice = config["openai-tts"].get("VOICE", "alloy")
                    self.workflow_logger.info("[OK] OpenAI TTS 初始化完成（fallback）")
                else:
                    self.openai_tts = None
            except Exception as e:
                self.workflow_logger.warning(f"OpenAI TTS 初始化失败: {e}")
                self.openai_tts = None
        else:
            self.openai_tts = None

        if self.general_video_tool == "sora":
            self.general_video_tool_legacy = Sora(config_path=llm_config_path)

        if self.captioning_tool == "nano-banana":
            self.captioning_tool_legacy = NanoBanana(config_path=llm_config_path)

        # ==================== 初始化新的工具包 ====================
        self.workflow_logger.info("初始化 CAMEL 工具包...")

        # 视频生成工具包
        self.video_toolkit = VideoGenerationToolkit(
            config_path=llm_config_path,
        )
        self.workflow_logger.info("[OK] VideoGenerationToolkit (Sora) 初始化完成")

        # 音频生成工具包
        self.audio_toolkit = AudioGenerationToolkit(
            config_path=llm_config_path,
        )
        self.workflow_logger.info("[OK] AudioGenerationToolkit (Qwen TTS) 初始化完成")

        # 图像生成工具包
        self.image_toolkit = ImageGenerationToolkit(
            config_path=llm_config_path,
        )
        self.workflow_logger.info("[OK] ImageGenerationToolkit (NanoBanana) 初始化完成")

        # 数学可视化工具包
        self.math_toolkit = MathVisualizationToolkit(
            config_path=llm_config_path,
        )
        self.workflow_logger.info("[OK] MathVisualizationToolkit (Manim) 初始化完成")

        # 视频评估工具包
        self.eval_toolkit = VideoEvaluationToolkit(
            evaluator_agent=self.evaluator,
        )
        self.workflow_logger.info("[OK] VideoEvaluationToolkit 初始化完成")

        # ==================== 初始化 RAG 系统 ====================
        self.workflow_logger.info("初始化 RAG 系统...")

        # 使用第三方 API 的 text-embedding-3-large 模型
        # 获取嵌入模型配置（使用与 GPT4_AZ 相同的 API 配置）
        embedding_config = self.agent_factory.config_loader.get_model_config("GPT4_AZ")

        self.rag_system = PaperRAGSystem(
            embedding_model_type="openai-compatible",
            embedding_model_name="text-embedding-3-large",  # 使用 text-embedding-3-large 模型
            embedding_api_key=embedding_config["api_key"],
            embedding_base_url=embedding_config["url"],
            chunk_size=1000,
            storage_path=self.log_dir / "vector_db",
            logger=self.workflow_logger,
        )
        self.workflow_logger.info("[OK] RAG 系统初始化完成")

        # 索引论文内容（如果有）
        if hasattr(self, "content_text") and self.content_text:
            self.paper_id = self.content_source.name
            self.workflow_logger.info(f"开始索引论文内容: {self.paper_id}")

            try:
                num_chunks = self.rag_system.index_paper(
                    paper_text=self.content_text,
                    paper_id=self.paper_id,
                    metadata={
                        "source": str(self.content_source),
                        "indexed_at": datetime.now().isoformat(),
                        "title": self.paper_id,
                    },
                )
                self.workflow_logger.info(
                    f"[OK] 论文索引完成，共 {num_chunks} 个文本分段"
                )
            except Exception as e:
                self.workflow_logger.warning(f"论文索引失败: {e}")
                self.workflow_logger.warning("RAG 检索功能将不可用，但不影响其他功能")
        else:
            self.workflow_logger.info("未找到论文内容，跳过 RAG 索引")
            self.paper_id = None

        self.workflow_logger.info("=" * 80)
        self.workflow_logger.info("所有工具包和 RAG 系统初始化完成")

        # ==================== 初始化 HMM³ 记忆系统 ====================
        from llms.memory import HierarchicalMultiModalMemory

        self.hmm_memory = HierarchicalMultiModalMemory(
            storage_path=self.log_dir / "hmm_memory",
            token_counter=self.planner.model.token_counter,
            token_limit=self.planner.model.token_limit,
            logger=self.workflow_logger,
        )

        # 将 Working Memory 注入到所有 Agent（启用记忆功能）
        shared_memory = self.hmm_memory.get_chat_memory()
        self.planner.memory = shared_memory
        self.art_agent.memory = shared_memory
        self.evaluator.memory = shared_memory
        self.task_agent.memory = shared_memory

        self.workflow_logger.info("✓ HMM³ 记忆系统已集成到所有 Agent")
        self.workflow_logger.info("=" * 80)

        # example
        if self.with_example:
            assert schedule_example_path is not None, "Example should be provided."
            with open(schedule_example_path, "r") as f:
                examples = json.load(f)
            self.high_example = examples["high_examples"]
            self.low_example = examples["low_examples"]
            self.manim_example = examples["MANIM_examples"]
        random.seed(0)

    def _set_constants(self) -> None:
        self.degra_subtask_dict: dict[Degradation, Subtask] = {
            "low resolution": "super-resolution",
            "noise": "denoising",
            "motion blur": "motion deblurring",
            "defocus blur": "defocus deblurring",
            "haze": "dehazing",
            "rain": "deraining",
            "dark": "brightening",
            "jpeg compression artifact": "jpeg compression artifact removal",
        }
        self.subtask_degra_dict: dict[Subtask, Degradation] = {
            v: k for k, v in self.degra_subtask_dict.items()
        }
        self.degradations = set(self.degra_subtask_dict.keys())
        self.subtasks = set(self.degra_subtask_dict.values())
        self.levels: list[Level] = ["very low", "low", "medium", "high", "very high"]

    def _ensure_audio(self, content: str, return_url=False) -> Path:
        target = self.curr_scene_dir / "audio.wav"
        if target.exists():
            return target

        # 优先使用新的音频工具包
        try:
            self.workflow_logger.info("使用 AudioGenerationToolkit 生成音频...")
            result = self.audio_toolkit.generate_speech(
                text=content, output_path=str(target)
            )
            self.workflow_logger.info(f"[OK] 音频生成成功: {result}")
        except Exception as e:
            self.workflow_logger.warning(f"AudioToolkit 失败: {e}")
            self.workflow_logger.warning("降级使用原有音频工具...")
            # 降级到原有工具
            try:
                result = self.audio_tool_legacy.return_audio(content)
            except Exception as e2:
                # 如果Qwen TTS也失败，尝试OpenAI TTS
                if hasattr(self, "openai_tts") and self.openai_tts is not None:
                    self.workflow_logger.warning(f"Qwen TTS 也失败: {e2}")
                    self.workflow_logger.warning("最终降级: 使用 OpenAI TTS...")
                    result = self.openai_tts.return_audio(
                        content, output_dir=str(self.curr_scene_dir)
                    )
                else:
                    raise RuntimeError(f"所有音频生成方法都失败了. Qwen: {e2}")

        # 检查结果是 URL 还是本地路径
        import shutil

        result_path = Path(str(result))

        if result_path.exists() and result_path.is_file():
            # 如果是本地文件，直接复制到目标位置
            if return_url:
                # 如果需要返回 URL，但我们只有本地文件，这通常用于 Talking Head
                # Talking Head 可能需要上传文件或者直接使用本地路径
                # 这里返回本地绝对路径的字符串形式
                return str(result_path.resolve())

            # 检查源和目标是否相同（避免 SameFileError）
            if result_path.resolve() != target.resolve():
                shutil.copy2(result_path, target)
            return target
        else:
            # 假设是 URL，进行下载
            if return_url:
                return result
            return Path(download_file(result, target))

    def _parse_duration(self, time_str: str) -> int:
        """
        解析时长字符串，支持多种格式：
        - "8 seconds", "10s", "8 econd", "9", "10 sec"
        返回整数秒数，默认 10 秒
        """
        import re

        if not time_str:
            return 10
        # 提取数字部分
        match = re.search(r"(\d+)", str(time_str))
        if match:
            return int(match.group(1))
        return 10  # 默认值

    def run(
        self, high_plan: Optional[list[Subtask]] = None
    ) -> None:  # low_plan: Optional[list[Subtask]]=None, cache: Optional[Path]=None
        if high_plan is not None:
            # 从文件加载
            with open(high_plan, "r", encoding="utf-8") as file:
                try:
                    self.high_plan = json.load(file)
                except json.JSONDecodeError:
                    file.seek(0)
                    content = file.read()
                    self.high_plan = extract_list_from_text(content)
        else:
            # 生成高层规划（现在直接返回 list[dict]）
            self.high_plan = self.high_planning()

        # high_plan 现在直接是 list[dict]，无需提取
        if isinstance(self.high_plan, list):
            self.high_plan_list = self.high_plan
        else:
            # 向后兼容：如果是字符串，尝试提取
            try:
                self.high_plan_list = extract_list_from_text(self.high_plan)
            except Exception as e:
                self.workflow_logger.error(f"Failed to extract high plan: {e}")
                raise

        # if self.plan_by=='GEMINI':
        #     self.high_plan_list = filter_gemini_content(self.high_plan_list)
        self.final_plan = []
        for i in range(len(self.high_plan_list)):  # len(self.high_plan_list)
            self.final_plan.append(
                {
                    "style": "",
                    "audio_content": "",
                    "source": "",
                    "prompt": "",
                    "scenario": "",
                    "time_cost": "",
                }
            )
            self.scene_idx = i
            self.low_planning(self.high_plan_list[i])  # self.high_plan_list[i]

        # 视频生成阶段 - 支持断点续传
        self.video_list = []
        start_scene = self.last_completed_scene + 1 if self.resume_mode else 0

        if self.resume_mode and start_scene > 0:
            print(f"\n{'=' * 60}")
            print("  🔄 断点续传模式")
            print(f"  从场景 {start_scene} 继续生成（已完成 {start_scene} 个场景）")
            print(f"{'=' * 60}\n")

            # 收集已完成的视频
            for i in range(start_scene):
                scene_video = self.work_dir / f"scene_{i}" / f"scene{i}.mp4"
                if os.path.exists(scene_video):
                    self.video_list.append(scene_video)
                    self.workflow_logger.info(f"✓ 加载已完成场景 {i}: {scene_video}")

        for i in range(
            start_scene, len(self.high_plan_list)
        ):  # len(self.high_plan_list)
            self.scene_idx = i
            print(f"\n{'=' * 60}")
            print(f"  🎬 正在生成场景 {i + 1}/{len(self.high_plan_list)}")
            print(f"{'=' * 60}\n")

            video_path = self.generate_(i)
            scene_video = (
                self.work_dir
                / f"scene_{self.scene_idx}"
                / "scene{}.mp4".format(self.scene_idx)
            )
            # 只添加成功生成的视频
            if video_path and os.path.exists(scene_video):
                self.video_list.append(scene_video)
                # 保存检查点
                self._save_checkpoint(last_completed_scene=i)
                self.workflow_logger.info(f"✓ 场景 {i} 生成成功，检查点已保存")
            else:
                self.workflow_logger.warning(f"跳过失败的场景 {i}")

        if self.video_list:
            print(f"\n{'=' * 60}")
            print(f"  🎞️  正在拼接 {len(self.video_list)} 个场景...")
            print(f"{'=' * 60}\n")
            concatenate_videos(self.video_list, self.final_video_path_)
            # 任务完成，清除检查点
            self._clear_checkpoint()
        else:
            self.workflow_logger.error("没有成功生成的视频，无法拼接")

    def high_planning(self) -> list:
        """
        Sets the initial plan.

        使用 CAMEL 结构化输出，high_plan_by_llm 直接返回 list[dict]，
        不再需要调用 setting_plan_format。
        """
        # 如果已存在规划文件，直接加载
        if os.path.exists(self.high_plan_path):
            with open(self.high_plan_path, "r", encoding="utf-8") as file:
                try:
                    high_plan_legal = json.load(file)
                    self.workflow_logger.info(
                        f"Loaded existing high plan: {len(high_plan_legal)} scenes"
                    )
                    return high_plan_legal
                except json.JSONDecodeError:
                    # 如果不是 JSON，尝试读取为文本
                    file.seek(0)
                    file.read()
                    self.workflow_logger.warning(
                        "High plan file is not JSON, regenerating..."
                    )

        if self.with_reflection:
            high_planning_success = False
            iter = 0
            eval_results = None
            high_plan = None
            while not high_planning_success and (iter < self.max_high_plan_iteration):
                # high_plan_by_llm 现在直接返回 list[dict]
                high_plan = self.high_plan_by_llm(eval_results, high_plan)
                high_plan_legal = high_plan  # 不需要再格式化
                high_planning_success, eval_results = self.high_evaluate_by_llm(
                    high_plan_legal
                )
                iter += 1
        else:
            # 直接获取结构化输出
            high_plan = self.high_plan_by_llm(eval_results=None, high_plan=None)
            high_plan_legal = high_plan  # 已经是 list[dict]

        self.workflow_logger.info(
            f"High Level Plan: {len(high_plan_legal)} scenes generated"
        )

        # 保存为 JSON
        with open(self.high_plan_path, "w", encoding="utf-8") as f:
            json.dump(high_plan_legal, f, ensure_ascii=False, indent=2)

        return high_plan_legal

    def high_plan_by_llm(self, eval_results=None, high_plan=None) -> list:
        """
        使用 CAMEL 结构化输出生成高层规划

        Returns:
            List[dict]: 场景列表，每个场景包含 SCENE, DESCRIPTION, TIME_ALLOCATION
        """
        import json

        if eval_results:
            # 重新规划时，将现有规划转换为字符串
            if isinstance(high_plan, list):
                high_plan_str = json.dumps(high_plan, ensure_ascii=False, indent=2)
            else:
                high_plan_str = str(high_plan)
            prompt = (
                high_plan_str
                + " \n "
                + prompts.high_level_replanning_prompt
                + eval_results
            )
        else:
            prompt = prompts.high_level_planning_prompt
            if self.with_example:
                prompt += " \n " + merge_dict_keys_values(self.high_example)

        # 添加结构化输出指令
        prompt += """

**OUTPUT FORMAT**: Return a JSON array of scenes. Each scene MUST have exactly these fields:
- "SCENE": Scene identifier (e.g., "SCENE1", "SCENE2")
- "DESCRIPTION": Detailed description of the scene
- "TIME_ALLOCATION": Duration in format "X seconds" (5-10 seconds only)

Example format:
[
  {"SCENE": "SCENE1", "DESCRIPTION": "...", "TIME_ALLOCATION": "9 seconds"},
  {"SCENE": "SCENE2", "DESCRIPTION": "...", "TIME_ALLOCATION": "8 seconds"}
]

Return ONLY the JSON array, no other text."""

        # 使用 CAMEL TaskAgent 进行任务分解和规划
        try:
            response_str = self.task_agent(
                prompt=prompt,
                content_text=self.content_text,
                response_format=List[HighPlanItem],  # 直接使用 Pydantic 模型列表
            )

            # 如果返回的是 Pydantic 对象的 JSON 字符串
            if isinstance(response_str, str):
                # 提取 JSON
                import re

                cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", response_str).strip()

                # 尝试解析
                try:
                    result = json.loads(cleaned)
                    # 如果是 {"scenes": [...]} 格式，提取 scenes
                    if isinstance(result, dict) and "scenes" in result:
                        result = result["scenes"]
                except json.JSONDecodeError:
                    # 如果解析失败，尝试直接使用
                    self.workflow_logger.warning(
                        f"JSON parsing failed, response: {response_str[:200]}"
                    )
                    result = []
            else:
                # 如果返回的是 Pydantic 对象
                if hasattr(response_str, "scenes"):
                    result = [scene.model_dump() for scene in response_str.scenes]
                else:
                    result = response_str

            self.workflow_logger.info(
                f"TaskAgent generated high-level plan: {len(result)} scenes"
            )
            return result

        except Exception as e:
            self.workflow_logger.error(
                f"Structured output failed: {e}, falling back to text parsing"
            )
            # 回退到原始方法
            response_str = self.planner(
                prompt=prompt,
                content_text=self.content_text,
            )
            # 尝试解析
            import re

            cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", response_str).strip()
            try:
                result = json.loads(cleaned)
                if isinstance(result, dict) and "scenes" in result:
                    result = result["scenes"]
                return result
            except:
                self.workflow_logger.error("Fallback parsing also failed")
                raise

    def high_evaluate_by_llm(self, high_plan) -> str:
        import json

        # 如果 high_plan 是 list/dict，转换为 JSON 字符串
        if isinstance(high_plan, (list, dict)):
            high_plan_str = json.dumps(high_plan, ensure_ascii=False, indent=2)
        else:
            high_plan_str = str(high_plan)

        prompt = prompts.high_level_evaluate_prompt + " \n " + high_plan_str
        response_str = self.evaluator(
            prompt=prompt,
            content_text=self.content_text,
        )

        # 评估结果是文本，不是代码，不应使用 eval！
        # 直接使用原始字符串
        eval_results = response_str
        success = classify_response(eval_results)
        self.workflow_logger.info(f"Eval_Results: {eval_results[:200]}...")
        return success, eval_results

    def low_planning(self, part_plan):
        plan_file = self.log_dir / f"file_{self.scene_idx}.json"
        self.final_plan[self.scene_idx]["scenario"] = part_plan["SCENE"]
        self.final_plan[self.scene_idx]["time_cost"] = part_plan["TIME_ALLOCATION"]
        self.final_plan[self.scene_idx]["audio_content"] = part_plan["DESCRIPTION"]
        if os.path.exists(plan_file):
            with open(plan_file, "r", encoding="utf-8") as file:
                loaded_plan = json.load(file)
                # 确保 scenario 和 time_cost 字段存在，即使从文件加载也保留
                if "scenario" not in loaded_plan:
                    loaded_plan["scenario"] = part_plan["SCENE"]
                if "time_cost" not in loaded_plan:
                    loaded_plan["time_cost"] = part_plan["TIME_ALLOCATION"]
                self.final_plan[self.scene_idx] = loaded_plan
                return None
        elif self.with_reflection:
            iter = 0
            eval_results = None
            low_plan = None
            low_plan_legal = None
            plan_idx = 2
            while plan_idx < 6 and iter < self.max_low_plan_iteration:
                low_plan = self.low_plan_by_llm(part_plan, eval_results, low_plan_legal)
                # 如果已经是 dict，直接使用，否则需要格式化
                if isinstance(low_plan, dict):
                    low_plan_legal = low_plan
                else:
                    low_plan_legal = self.setting_plan_format(low_plan)
                plan_idx, eval_results = self.low_evaluate_by_llm(
                    plan_idx, low_plan_legal
                )
                iter += 1

            # 循环结束后，保存最后的规划（即使没有通过所有评估）
            if low_plan_legal:
                extracted_plan = (
                    extract_dict(low_plan_legal)
                    if not isinstance(low_plan_legal, dict)
                    else low_plan_legal
                )
                # 确保 scenario 和 time_cost 字段存在
                if "scenario" not in extracted_plan or not extracted_plan["scenario"]:
                    extracted_plan["scenario"] = part_plan["SCENE"]
                if "time_cost" not in extracted_plan or not extracted_plan["time_cost"]:
                    extracted_plan["time_cost"] = part_plan["TIME_ALLOCATION"]
                self.final_plan[self.scene_idx] = extracted_plan
                self.workflow_logger.info(
                    f"Low plan saved (iterations={iter}, plan_idx={plan_idx}): style={extracted_plan.get('style', 'unknown')}"
                )
        else:
            low_plan = self.low_plan_by_llm(
                part_plan, eval_results=None, low_plan_legal=None
            )
            # 如果已经是 dict，直接使用，否则需要格式化
            if isinstance(low_plan, dict):
                low_plan_legal = low_plan
            else:
                low_plan_legal = self.setting_plan_format(low_plan)
            extracted_plan = extract_dict(low_plan_legal)
            # 确保 scenario 和 time_cost 字段存在
            if "scenario" not in extracted_plan or not extracted_plan["scenario"]:
                extracted_plan["scenario"] = part_plan["SCENE"]
            if "time_cost" not in extracted_plan or not extracted_plan["time_cost"]:
                extracted_plan["time_cost"] = part_plan["TIME_ALLOCATION"]
            self.final_plan[self.scene_idx] = extracted_plan

        with open(plan_file, "w", encoding="utf-8") as file:
            json.dump(self.final_plan[self.scene_idx], file)

    def low_plan_by_llm(self, part_plan, eval_results, low_plan_legal) -> dict:
        """
        使用 CAMEL 结构化输出生成低层规划

        Returns:
            dict: 低层规划，包含 style, audio_content, source, prompt, scenario, time_cost
        """
        import json
        import re

        if eval_results:
            # 重新规划时，将现有规划转换为字符串
            if isinstance(low_plan_legal, dict):
                low_plan_str = json.dumps(low_plan_legal, ensure_ascii=False, indent=2)
            else:
                low_plan_str = str(low_plan_legal)
            prompt = (
                low_plan_str
                + " \n "
                + prompts.low_level_replanning_prompt
                + eval_results
            )
        else:
            prompt = merge_dict_keys_values(
                prompts.low_level_planning_prompt
            ) + merge_dict_keys_values(part_plan)
            if self.with_example:
                prompt += (
                    "Here are some examples, not the scene I want to ask you:"
                    + " \n "
                    + merge_dict_keys_values(self.low_example)
                )

        # ==================== HMM³ 综合上下文：整合多层记忆 ====================
        if not eval_results and hasattr(self, "hmm_memory"):
            try:
                scene_description = (
                    part_plan.get("SCENE", "") + " " + part_plan.get("DESCRIPTION", "")
                )
                self.workflow_logger.info(
                    f"[HMM³] 生成综合上下文: {scene_description[:80]}..."
                )

                # 使用 HMM³ 获取综合上下文（整合RAG + Episode + Procedural）
                enhanced_context = self.hmm_memory.get_context_for_planning(
                    current_scene_idx=self.scene_idx,
                    scene_description=scene_description,
                    rag_system=self.rag_system if hasattr(self, "rag_system") else None,
                    include_tool_recommendations=False,  # 在低层规划时不包含工具推荐
                )

                if enhanced_context:
                    prompt = f"""{prompt}

# 综合参考上下文（HMM³整合）
{enhanced_context}
"""
                    self.workflow_logger.info(
                        f"[OK] HMM³ 上下文注入成功 ({len(enhanced_context)} 字符)"
                    )
            except Exception as e:
                self.workflow_logger.warning(
                    f"HMM³ 上下文生成失败: {e}，使用基础提示词"
                )

        # 添加结构化输出指令
        prompt += """

**OUTPUT FORMAT**: Return a JSON object with exactly these fields:
- "style": One of "Slides", "Professional", "Captioning", "General Video" (NOT "Talking Heads")
- "audio_content": Narration text for this scene
- "source": Source reference like "Fig. 1", "Table 1", or "AI-generated"
- "prompt": Visual generation prompt
- "scenario": Scene description
- "time_cost": Duration in format "X seconds"

Example:
{
  "style": "General Video",
  "audio_content": "...",
  "source": "AI-generated",
  "prompt": "...",
  "scenario": "...",
  "time_cost": "9 seconds"
}

Return ONLY the JSON object, no other text."""

        # 使用 CAMEL 结构化输出
        try:
            response_str = self.planner(
                prompt=prompt,
                content_text=self.content_text,
                response_format=LowPlanDetail,  # 使用 Pydantic 模型
            )

            # 处理返回结果
            if isinstance(response_str, str):
                cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", response_str).strip()
                try:
                    low_plan = json.loads(cleaned)
                except json.JSONDecodeError as e:
                    self.workflow_logger.warning(f"JSON parsing failed: {e}")
                    # 尝试修复
                    cleaned = re.sub(r",\s*}", "}", cleaned)
                    cleaned = re.sub(r",\s*]", "]", cleaned)
                    low_plan = json.loads(cleaned)
            elif hasattr(response_str, "model_dump"):
                # Pydantic 对象
                low_plan = response_str.model_dump()
            else:
                low_plan = response_str

            self.workflow_logger.info(
                f"Low_plan structured output: style={low_plan.get('style', 'unknown')}"
            )
            return low_plan

        except Exception as e:
            self.workflow_logger.error(f"Structured output failed: {e}")
            raise

    def validate_slides_source_format(self, source, style):
        """
        验证 Slides 风格的 source 是否符合格式要求

        Args:
            source: source 字段的值
            style: style 字段的值

        Returns:
            (is_valid, error_message): (是否有效, 错误信息)
        """
        if style and "slides" in style.lower():
            if not source or not isinstance(source, str):
                return False, "Slides 风格的 source 不能为空"

            source = source.strip()

            # 定义有效的格式模式（使用 \s* 允许零个或多个空格）
            valid_patterns = [
                # 匹配: Fig. 1, Fig 1, Fig.1, Fig.2c 等
                r"^Fig\.?\s*\d+",
                # 匹配: Figure. 1, Figure 1, Figure.1 等
                r"^Figure\.?\s*\d+",
                # 匹配: Table. 1, Table 1, Table.1 等
                r"^Table\.?\s*\d+",
                # 匹配: Extended Data Fig. 1, Extended Data Fig 1, Extended Data Fig.1 等
                r"^Extended\s+Data\s+Fig\.?\s*\d+",
                # 匹配: Extended Data Figure. 1, Extended Data Figure 1 等
                r"^Extended\s+Data\s+Figure\.?\s*\d+",
                # 匹配: Extended Data Table. 1, Extended Data Table 1 等
                r"^Extended\s+Data\s+Table\.?\s*\d+",
            ]

            # 检查是否符合任一有效格式
            matches_format = any(
                re.match(pattern, source, re.IGNORECASE) for pattern in valid_patterns
            )

            if not matches_format:
                # 更新错误信息以反映所有支持的格式
                error_message = f"Slides 风格的 source 格式不正确。当前值: '{source}'。必须是 'Fig. X', 'Figure X', 'Table X', 'Extended Data Fig. X', 或 'Extended Data Table X' 等格式。"
                self.workflow_logger.warning(
                    f"Source format validation failed: {error_message}"
                )
                return False, error_message

            return True, None

        return True, None  # 非 Slides 风格不需要验证

    def validate_general_video_source(self, source):
        """
        验证 General Video 风格的 source 是否合理

        Args:
            source: source 字段的值

        Returns:
            (is_valid, error_message): (是否有效, 错误信息)
        """
        if not source or not isinstance(source, str):
            return True, None  # General Video的source可以为空

        source = source.strip()

        # 定义图表引用的格式模式（这些不应该出现在General Video中）
        figure_patterns = [
            r"^Fig\.\s*\d+",  # Fig. 1, Fig. 2, etc.
            r"^Figure\s+\d+",  # Figure 1, Figure 2, etc.
            r"^Extended\s+Data\s+Fig\.\s*\d+",  # Extended Data Fig. 1, etc.
            r"^Extended\s+Data\s+Figure\s+\d+",  # Extended Data Figure 1, etc.
            r"^Table\s+\d+",  # Table 1, Table 2, etc.
        ]

        # 检查是否包含图表引用格式
        matches_figure_format = any(
            re.match(pattern, source, re.IGNORECASE) for pattern in figure_patterns
        )

        if matches_figure_format:
            return (
                False,
                f"General Video风格的source不应该包含图表引用（如 '{source}'）。如果场景中提到了图表，应该使用Slides风格。General Video的source应该是'Real_photo'或'AI-generated'。",
            )

        return True, None

    def low_evaluate_by_llm(self, plan_idx, low_plan_legal):
        import json

        # 如果 low_plan_legal 是 dict，转换为 JSON 字符串
        if isinstance(low_plan_legal, dict):
            low_plan_str = json.dumps(low_plan_legal, ensure_ascii=False, indent=2)
        else:
            low_plan_str = str(low_plan_legal)

        while plan_idx < 6:
            current_sec = self.low_plan_order[plan_idx - 2]
            pattern = rf'"{current_sec}":\s*(?:"([^"]*)"|(\{{.*?\}})|(\[.*?\]))'
            match = re.search(pattern, low_plan_str, re.DOTALL)
            if match:
                self.final_plan[self.scene_idx][current_sec] = (
                    match.group(1)
                    if match.group(1)
                    else match.group(2)
                    if match.group(2)
                    else match.group(3)
                )

            # 对于 source 字段（plan_idx=4），先进行格式验证
            if current_sec == "source" and "style" in self.final_plan[self.scene_idx]:
                style = self.final_plan[self.scene_idx].get("style", "")
                source = self.final_plan[self.scene_idx].get("source", "")

                # 验证Slides风格的source格式
                if "slides" in style.lower():
                    is_valid, error_msg = self.validate_slides_source_format(
                        source, style
                    )
                    if not is_valid:
                        error_feedback = f"格式验证失败: {error_msg}. 请修改 source 字段为正确的格式。"
                        self.workflow_logger.warning(
                            f"Source format validation failed: {error_msg}"
                        )
                        return plan_idx, error_feedback

                # 验证General Video风格的source不应该包含图表引用
                elif "general" in style.lower():
                    is_valid, error_msg = self.validate_general_video_source(source)
                    if not is_valid:
                        error_feedback = f"格式验证失败: {error_msg}. General Video风格不应该引用论文中的图表，如果场景中提到了图表，应该考虑使用Slides风格。"
                        self.workflow_logger.warning(
                            f"General Video source validation failed: {error_msg}"
                        )
                        return plan_idx, error_feedback

            prompt = (
                prompts.low_level_evaluate_prompt
                + prompts.low_level_evaluate_prompt_list[plan_idx - 2]
                + str(self.final_plan[self.scene_idx])
            )
            response_str = self.evaluator(
                prompt=prompt,
                content_text=self.content_text,
            )

            # 评估结果是文本，不需要 eval
            # 直接使用文本判断 YES/NO
            eval_results = response_str
            success = classify_response(eval_results)
            self.workflow_logger.info(f"Eval_Results: {eval_results}")

            # 对于 source 字段，即使 LLM 返回 YES，也要再次验证格式
            if (
                current_sec == "source"
                and success
                and "style" in self.final_plan[self.scene_idx]
            ):
                style = self.final_plan[self.scene_idx].get("style", "")
                source = self.final_plan[self.scene_idx].get("source", "")

                # 再次验证Slides风格的source格式
                if "slides" in style.lower():
                    is_valid, error_msg = self.validate_slides_source_format(
                        source, style
                    )
                    if not is_valid:
                        success = False
                        error_feedback = f"LLM 评估通过，但格式验证失败: {error_msg}. 请修改 source 字段为正确的格式。"
                        self.workflow_logger.warning(
                            f"Post-LLM validation failed: {error_msg}"
                        )
                        eval_results = error_feedback

                # 再次验证General Video风格的source
                elif "general" in style.lower():
                    is_valid, error_msg = self.validate_general_video_source(source)
                    if not is_valid:
                        success = False
                        error_feedback = f"LLM 评估通过，但格式验证失败: {error_msg}. General Video风格不应该引用论文中的图表，如果场景中提到了图表，应该考虑使用Slides风格。"
                        self.workflow_logger.warning(
                            f"Post-LLM General Video validation failed: {error_msg}"
                        )
                        eval_results = error_feedback

            if not success:
                return plan_idx, eval_results
            if success:
                plan_idx += 1
        return plan_idx, eval_results

    def generate_(self, scene_idx):
        self.curr_scene_dir = self.work_dir / "scene_{}".format(scene_idx)
        if not os.path.isdir(self.curr_scene_dir):
            self.curr_scene_dir.mkdir()
        style = self.final_plan[scene_idx]["style"].lower()
        if "general" in style.lower():
            video_path = self.general_work(scene_idx)
        elif (
            "prof" in style.lower()
            or "scie" in style.lower()
            or "math" in style.lower()
            or "mol" in style.lower()
        ):
            video_path = self.professional_work(scene_idx)
        elif "cap" in style.lower():
            video_path = self.captioning_work(scene_idx)
        elif "slides" in style.lower():
            video_path = self.slides_work(scene_idx)
        else:
            print("error: Please check the style file")
        return video_path

    def math_single_work(self, plan, eval_results=None, code_str=None):
        if eval_results is None:
            # 改进的初始代码生成prompt
            prompt = """Write a MANIM animation function for mathematical visualization.

**TASK:** Create an `animate(self)` function that visualizes: {source}

**CONTENT TO VISUALIZE:** {prompt}

**CRITICAL REQUIREMENTS:**
1. Function signature: MUST be `def animate(self):` (exactly this format, no other parameters)
2. **LAYOUT RULE - AVOID TEXT OVERLAP:**
   - **RIGHT SIDE (1/3 of screen) is RESERVED for text display** - DO NOT place animations there!
   - **LEFT SIDE (2/3 of screen) is for your animation** - All elements MUST stay in this area
   - **Positioning guideline:** Use `left_area_center = LEFT * (config.frame_width / 6)` to get the center of left area
   - **Recommended positioning:** `.move_to(left_area_center + DOWN*0.8)` or `.move_to(LEFT*2 + DOWN*0.5)`
   - **DO NOT use:** `.to_corner(DR)`, `.to_edge(RIGHT)`, or any positioning that extends into the right 1/3
   - **For long formulas:** Reduce font size (24-28) to fit within left area width
   - **Recommended font sizes:** Short formulas: 28-32, Medium formulas: 26-28, Long formulas: 24-26
3. NO imports: Do NOT include any `import` statements - MANIM is already imported in the parent class
4. Indentation: All code inside the function MUST be indented with 4 spaces
5. **ANIMATION COMPLETENESS: CRITICAL - You MUST play ALL objects you create!**
   - If you create an object (formula, graph, shape, text, etc.), you MUST include it in a `self.play()` call
   - Do NOT create objects without animating them
   - Every created object should appear in the animation sequence
   - Use multiple `self.play()` calls to show different elements sequentially
   - Example: If you create `formula`, `graph`, and `text`, you must have `self.play(Write(formula))`, `self.play(Create(graph))`, `self.play(FadeIn(text))`, etc.
6. **CONTENT COMPLETENESS REQUIREMENTS: Ensure key elements from prompt are visualized!**
   - Read the prompt carefully and identify the MOST IMPORTANT elements:
     * Mathematical formulas or equations (e.g., "g = 2 * ν_L / ν_c")
     * Key numerical values or targets (e.g., "10 parts-per-trillion")
     * Main processes or changes (e.g., "noise decreasing", "accelerator ON/OFF")
   - **IMPORTANT:** If the prompt mentions a formula, you should display it using MathTex
   - **IMPORTANT:** If the prompt mentions a key process or change, consider visualizing it
   - Keep animations focused and concise - prioritize the most important elements
   - Ensure the animation matches the prompt description without being overly complex
7. **ANIMATION STRUCTURE: Keep it simple and focused!**
   - For prompts with multiple elements, create 2-4 logical steps (not too many)
   - Each step should: (1) create/animate elements, (2) add `self.wait(1-2)` for viewing
   - Use progressive disclosure: show elements sequentially, but keep it concise
   - Structure example:
     * Step 1: Show main elements → `self.play(...)` → `self.wait(1-2)`
     * Step 2: Add supporting elements if needed → `self.play(...)` → `self.wait(1-2)`
     * Step 3: Final wait → `self.wait(1-2)`
   - Each `self.wait()` call should be 1-2 seconds
   - Keep total animation steps reasonable (2-4 steps, not more)
   - Use smooth transitions: FadeIn, Write, Create, etc.
8. Ending: MUST end with `self.wait(X)` where X is 1 or 2 (e.g., `self.wait(1)` or `self.wait(2)`), ensuring this final wait allows viewers to see all animated content
9. Mathematical focus: Create intuitive mathematical visualizations (graphs, equations, geometric shapes, etc.)
10. **CODE LENGTH LIMIT (CRITICAL):**
   - **Maximum 100 lines of code** (including def and final wait) - keep videos concise!
   - **Maximum 4-6 animation steps** - focus on the most important concepts
   - **Each step:** Create element → Animate with self.play() → Wait 1-2 seconds
   - **Prioritize quality over quantity:** Show 2-3 KEY concepts clearly, not everything
   - **If prompt has many elements:** Choose the MOST IMPORTANT formula or diagram only
   - **Example structure (40-50 lines):**
     ```
     def animate(self):
         left_area_center = LEFT * (config.frame_width / 6)

         # Step 1: Main formula (10-15 lines)
         formula = MathTex(r"...", font_size=28)
         formula.move_to(left_area_center)
         self.play(Write(formula))
         self.wait(1)

         # Step 2: Highlight key term (10-15 lines)
         self.play(Indicate(formula))
         self.wait(1)

         # Step 3: Optional supporting element (10-15 lines)
         text = Text("...", font_size=20).next_to(formula, DOWN)
         self.play(FadeIn(text))
         self.wait(2)
     ```

**CRITICAL STRING HANDLING RULES:**
- **ALL strings containing LaTeX math formulas MUST use raw strings:** Use r"..." prefix for ALL MathTex strings
- **Example:** MathTex(r"g = 2 \\times \\frac{{u_L}}{{u_c}}") - Note the double backslashes inside raw strings
- **String completeness:** EVERY string MUST be properly closed with matching quotes. Check that every opening quote has a closing quote.
- **Multi-line strings:** If a string spans multiple lines, use triple quotes with r prefix (r followed by three quotes) or keep it on one line
- **Never truncate strings:** Ensure all strings are complete and properly terminated
- **Common LaTeX commands:** Use \\times for ×, \\frac{{a}}{{b}} for fractions, \\sum for ∑, \\int for ∫, etc.
- **Verify:** Before outputting, verify that every string literal starts with a quote and ends with a matching quote

**MANIM FUNCTIONS AVAILABLE (no import needed):**
- Create, FadeIn, FadeOut, Write, Transform
- Text, MathTex, Tex
- Axes, NumberPlane, Graph
- Dot, Circle, Rectangle, Arrow, Line
- VGroup, always_redraw
- Colors: BLUE, RED, GREEN, YELLOW, WHITE, etc.
- Directions: UP, DOWN, LEFT, RIGHT, DL (down-left), UR (up-right), etc.

**CRITICAL OUTPUT REQUIREMENTS:**
- Output ONLY the raw Python code, starting with `def animate(self):` and ending with `self.wait(X)`
- DO NOT include any markdown code block markers (no ```python, no ```, no markdown formatting)
- DO NOT include any explanations, comments outside the code, or text before/after the code
- The output must be pure Python code that can be directly inserted into a file
- Example of CORRECT output:
def animate(self):
    formula = MathTex(r"x^2 + y^2 = r^2", font_size=48).shift(DOWN*0.8 + LEFT*1.2)
    self.play(Write(formula))
    self.wait(2)

- Example of WRONG output (DO NOT DO THIS):
```python
def animate(self):
    ...
```
OR
Here's the code:
def animate(self):
    ...

Example:""".format(source=plan["source"], prompt=plan["prompt"])

            prompt_r = (
                "Rewrite this prompts as A WHOLE sentence to make it fits as a caption in a video. Keep the word with around 5 words perline"
                + ' using "\n" to separate lines. JUST A MEANINGFUL sentence!'
            )
            # 直接使用 LLM 返回的文本，不需要 eval()
            plan["prompt"] = self.art_agent(
                prompt=prompt_r + "\n" + plan["prompt"],
            )

            # ==================== RAG 检索：注入公式、图表等细节 ====================
            rag_context = ""
            if self.paper_id and hasattr(self, "rag_system"):
                try:
                    # 检索与数学公式、方程相关的内容
                    query = f"公式 方程 数学表达式 {plan.get('source', '')} {plan.get('prompt', '')}"
                    self.workflow_logger.info(f"RAG 检索 (Manim): {query[:80]}...")

                    results = self.rag_system.search(
                        query=query, top_k=2, paper_id=self.paper_id
                    )

                    if results:
                        rag_context = "\n\n# 论文中的相关内容（用于准确的公式和细节）\n"
                        for i, result in enumerate(results):
                            rag_context += f"[参考 {i + 1}]:\n{result['text']}\n\n"

                        self.workflow_logger.info(
                            f"[OK] RAG 检索成功 (Manim)，注入 {len(rag_context)} 字符"
                        )
                except Exception as e:
                    self.workflow_logger.warning(f"RAG 检索失败 (Manim): {e}")

            # 直接获取 LLM 返回的字符串，不使用 eval()
            code_str = self.art_agent(
                prompt=prompt + rag_context + self.manim_example,
                content_text=self.content_text,
            )
        else:
            # eval_results 是评估反馈，用于指导代码修改
            # 需要根据评估反馈来修改代码
            if code_str is None:
                # 如果没有代码，重新生成（不应该发生，但作为保护）
                # 重新构建 prompt
                prompt = """
    You are an expert in creating MANIM animations for scientific content.

    Source: {source}
    Content: {prompt}

    Requirements:
    - Layout: LEFT 2/3 for animation, RIGHT 1/3 for text
    - Font sizes: Long formulas 24-28, Short formulas 28-32
    - Code length: Maximum 100 lines
    - Animation steps: 4-6 steps maximum
    - Positioning: Use left_area_center = LEFT * (config.frame_width / 6)

    Output ONLY the animate(self) method code.
    """.format(source=plan["source"], prompt=plan["prompt"])
                code_str = self.art_agent(
                    prompt=prompt + self.manim_example,
                    content_text=self.content_text,
                )
            else:
                # 根据评估反馈修改现有代码
                # eval_results 包含评估反馈（YES/NO及原因）
                modification_prompt = f"""The following evaluation feedback was provided for the MANIM animation code:
{eval_results}

Please modify the code to address the feedback. Output ONLY the corrected MANIM animation code, nothing else. The code must:
- Start with `def animate(self):`
- End with `self.wait(X)` where X is 1 or 2 (e.g., `self.wait(1)` or `self.wait(2)`)
- Have proper 4-space indentation
- Contain NO import statements
- Be simple and under 100 lines
- **CRITICAL:** Ensure ALL strings are complete and properly closed with matching quotes
- **CRITICAL:** All MathTex strings MUST use raw strings `r"..."` with double backslashes for LaTeX commands
- **CRITICAL:** Each major element from the prompt (formulas, processes, numerical values) MUST have its own animation step
- **CRITICAL:** If prompt mentions a formula, you MUST display it using MathTex
- **CRITICAL:** If prompt mentions a process/change (e.g., "noise decreasing", "accelerator ON/OFF"), you MUST visualize it
- **CRITICAL:** Break complex content into logical steps with `self.wait(1-2)` calls between steps
- **CRITICAL:** Each `self.wait()` should be 1-2 seconds, not longer

**STRING VALIDATION:**
- Every string must start and end with matching quotes
- No truncated strings
- LaTeX formulas: Use `r"\\times"` not `r"times"` or truncated versions

**CONTENT COMPLETENESS:**
- Verify that key elements (formulas, processes, numerical values) from the prompt are addressed
- Ensure the animation tells a complete visual story matching the prompt description
- Use progressive disclosure: show elements step by step, not all at once

Current code to modify:
{code_str}"""
                code_str = self.art_agent(
                    prompt=modification_prompt,
                    content_text=self.content_text,
                )
        # 提取代码（移除 markdown 标记等）
        code_str = extract_code(code_str)

        # 格式化代码（确保格式正确）
        if (
            code_str
            and isinstance(code_str, str)
            and code_str.strip().startswith("def animate")
        ):
            # 只有确认是代码才格式化
            code_str = self.art_agent(
                prompt=prompts.pro_format_prompt + "\n" + code_str,
            )
            # 再次提取（格式化后可能又包含 markdown）
            code_str = extract_code(code_str)
        # 再次确保代码是干净的（移除任何残留的 markdown 标记和多余空白）
        if code_str:
            code_str = re.sub(
                r"^```(?:python)?\s*\n?", "", code_str, flags=re.MULTILINE
            )
            code_str = re.sub(r"\n?```\s*$", "", code_str, flags=re.MULTILINE)
            code_str = code_str.strip()
            # 确保代码以 def animate(self): 开头
            if not code_str.startswith("def animate(self):"):
                # 尝试找到 def animate(self): 的位置
                match = re.search(r"def animate\(self\):", code_str)
                if match:
                    code_str = code_str[match.start() :]

        video_path = None
        max_retries = 5
        retry_count = 0
        while video_path is None and retry_count < max_retries:
            # 尝试自动修复常见的字符串问题
            from utils.textwork import auto_fix_common_string_issues

            code_str, was_auto_fixed = auto_fix_common_string_issues(code_str)
            if was_auto_fixed:
                self.workflow_logger.info("自动修复了代码中的常见字符串问题")

            # 在写入文件前验证代码
            is_valid, validation_error = validate_code_syntax(code_str)
            if not is_valid:
                self.workflow_logger.warning(
                    f"代码验证失败 (尝试 {retry_count + 1}/{max_retries}): {validation_error}"
                )
                # 如果验证失败，尝试修复
                if retry_count < max_retries - 1:
                    fix_prompt = f"""The following code failed validation:
{validation_error}

Please fix the code. The code must:
- Start with `def animate(self):`
- End with `self.wait(X)` where X is 1 or 2 (e.g., `self.wait(1)` or `self.wait(2)`)
- Have proper 4-space indentation
- Contain NO import statements
- **CRITICAL:** Ensure ALL strings are complete and properly closed with matching quotes
- **CRITICAL:** All MathTex strings MUST use raw strings r"..." with double backslashes for LaTeX commands

**LAYOUT AND POSITIONING (CRITICAL):**
- **RIGHT 1/3 of screen is RESERVED for text** - DO NOT place animations there!
- **LEFT 2/3 of screen is for animation** - All elements MUST stay in this area
- **Use this positioning:** `left_area_center = LEFT * (config.frame_width / 6)` then `.move_to(left_area_center + DOWN*0.8)`
- **AVOID:** `.to_corner(DR)`, `.to_edge(RIGHT)`, `.to_edge(UP)`, or any positioning extending into right 1/3
- **Font sizes:** Long formulas: 24-28, Short formulas: 28-32, Text labels: 18-22
- **Element widths:** Keep rectangles/boxes width <= 3.5 to fit in left area

**CODE LENGTH LIMIT (CRITICAL):**
- **Maximum 100 lines of code** (including def and final wait)
- **Maximum 4-6 animation steps** - keep it simple and focused
- **Each step:** Create element → Animate → Wait 1-2 seconds
- **Prioritize:** Show ONLY the most important 2-3 concepts from the prompt
- **If content is complex:** Choose the KEY formula or diagram, not everything

**CONTENT REQUIREMENTS:**
- Each major element from prompt (formulas, processes) MUST have its own animation step
- If prompt mentions a formula, display it using MathTex
- If prompt mentions a process/change, visualize it simply
- Break into logical steps with `self.wait(1-2)` between steps

Current code:
{code_str}

Output ONLY the corrected code, nothing else. No markdown, no explanations."""
                    code_str = self.art_agent(
                        prompt=fix_prompt,
                        content_text=self.content_text,
                    )
                    code_str = extract_code(code_str)
                    # 清理代码
                    if code_str:
                        code_str = re.sub(
                            r"^```(?:python)?\s*\n?", "", code_str, flags=re.MULTILINE
                        )
                        code_str = re.sub(
                            r"\n?```\s*$", "", code_str, flags=re.MULTILINE
                        )
                        code_str = code_str.strip()
                        if not code_str.startswith("def animate(self):"):
                            match = re.search(r"def animate\(self\):", code_str)
                            if match:
                                code_str = code_str[match.start() :]
                    # 再次验证修复后的代码
                    is_valid, validation_error = validate_code_syntax(code_str)
                    if not is_valid:
                        self.workflow_logger.warning(
                            f"修复后代码仍无效: {validation_error}"
                        )
                        retry_count += 1
                        continue
                    retry_count += 1
                    continue
                else:
                    self.workflow_logger.error(
                        f"代码验证失败，无法修复: {validation_error}"
                    )
                    return None, None

            try:
                # 优先使用新的数学可视化工具包
                try:
                    self.workflow_logger.info(
                        "使用 MathVisualizationToolkit (Manim) 生成视频..."
                    )
                    # 先写入代码到文件（保持原有逻辑）
                    replace_animate(self.animate_path, code_str)
                    # 使用工具包执行（代码已写入文件，只需传递目录和plan）
                    video_path = self.math_toolkit.generate_manim_video(
                        plan=plan, scene_dir=str(self.curr_scene_dir)
                    )
                    self.workflow_logger.info(f"[OK] Manim 视频生成成功: {video_path}")
                except Exception as toolkit_error:
                    self.workflow_logger.warning(f"MathToolkit 失败: {toolkit_error}")
                    # 根据用户选择：直接跳过这个场景
                    self.workflow_logger.error("Manim 场景生成失败，跳过该场景")
                    raise toolkit_error
            except Exception as e:
                retry_count += 1
                error_message = str(e)
                error_type = type(e).__name__

                # 构建详细的错误修复prompt
                error_fix_prompt = prompts.pro_gen_prompt.format(
                    error_message=f"Error Type: {error_type}\nError Details: {error_message}",
                    code_str=code_str,
                )

                self.workflow_logger.warning(
                    f"MANIM code execution failed (attempt {retry_count}/{max_retries}): {error_type} - {error_message}"
                )

                # 使用详细的错误修复prompt（不使用 eval）
                code_str = self.evaluator(
                    prompt=error_fix_prompt,
                    content_source=self.content_source,
                    content_text=self.content_text,
                )
                # 再次格式化
                code_str = self.evaluator(
                    prompt=prompts.pro_format_prompt + "\n" + code_str,
                )
                code_str = extract_code(code_str)
                # 再次清理代码（移除 markdown 标记）
                if code_str:
                    code_str = re.sub(
                        r"^```(?:python)?\s*\n?", "", code_str, flags=re.MULTILINE
                    )
                    code_str = re.sub(r"\n?```\s*$", "", code_str, flags=re.MULTILINE)
                    code_str = code_str.strip()
                    # 确保代码以 def animate(self): 开头
                    if not code_str.startswith("def animate(self):"):
                        match = re.search(r"def animate\(self\):", code_str)
                        if match:
                            code_str = code_str[match.start() :]

                if retry_count >= max_retries:
                    self.workflow_logger.error(
                        f"Failed to generate valid MANIM code after {max_retries} attempts. Last error: {error_message}"
                    )
                    # 不抛出异常,返回None让外层循环继续,最终触发降级机制
                    return None, None
        return code_str, video_path

    def professional_work(self, scene_idx):
        video_success = False
        iter = 0
        plan = self.final_plan[scene_idx]
        code_str = None
        eval_results = None

        self.curr_video_path = self.curr_scene_dir / "video.mp4"

        # 直接使用 LLM 返回的文本，不需要 eval()
        style_ = self.evaluator(
            prompt=prompts.pro_classify_prompt + plan["prompt"],
        )
        if "math" in style_.lower():
            if os.path.exists(self.curr_video_path):
                pass
            else:
                # 最多3次评估-修复迭代,之后降级到captioning
                max_eval_iterations = 5
                while not video_success and iter < max_eval_iterations:
                    code_str, video_path = self.math_single_work(
                        plan, eval_results, code_str
                    )
                    # 如果math_single_work返回None,说明代码生成失败
                    if video_path is None:
                        self.workflow_logger.warning(
                            f"Math code generation failed in iteration {iter + 1}/{max_eval_iterations}"
                        )
                        iter += 1
                        continue
                    video_success, eval_results = self.video_evaluate_by_mllm(
                        plan, video_path, type="video"
                    )
                    if not video_success:
                        self.workflow_logger.warning(
                            f"Math video evaluation failed in iteration {iter + 1}/{max_eval_iterations}. Evaluation feedback: {eval_results}"
                        )
                    iter += 1

                # 检查是否达到最大迭代次数仍未成功
                if not video_success and iter >= max_eval_iterations:
                    self.workflow_logger.warning(
                        f"Math video generation failed after {iter} evaluation-fix attempts. Falling back to Captioning (Image-to-Video) generation."
                    )
                    # 降级为 General Video
                    self.final_plan[scene_idx]["style"] = (
                        "General Video (fallback from math after 3 eval attempts)"
                    )
                    return self.general_work(scene_idx)

                # video_path 已经是 scene_8/video.mp4 (render_video 的输出)
                # 如果路径不同，直接复制，避免重新编码导致内容变化
                # 使用 Path.resolve() 确保正确比较路径（避免 str vs Path 类型问题）
                import shutil

                if Path(video_path).resolve() != Path(self.curr_video_path).resolve():
                    shutil.copy2(video_path, self.curr_video_path)
        elif "mol" in style_.lower():
            if os.path.exists(self.curr_video_path):
                pass
            else:
                prompt_mol = (
                    f"Please return the most related name  'X' of the protein in {plan['source']} and {plan['prompt']}. Keep it concise and brief."
                    + " Return the name ONLY"
                )

                # 直接使用 LLM 返回的文本，不需要 eval()
                pdb_name = self.evaluator(
                    prompt=prompt_mol,
                )
                audio_mol = f"Optimize the {plan['audio_content']} to transform it into an introduction related to molecular biology, mentioning the protein {pdb_name}, without exceeding 50 words. Return the UPDATED prompt ONLY"
                self.final_plan[scene_idx]["audio_content"] = self.evaluator(
                    prompt=audio_mol,
                )
                # pdb_name = _load_json_dict(pdb_name)['name']
                ids = name_to_pdb_ids(pdb_name)
                if not ids:
                    self.workflow_logger.warning(
                        f"No PDB ID found for '{pdb_name}'. Falling back to General Video generation."
                    )
                    # 降级为 General Video
                    self.final_plan[scene_idx]["style"] = (
                        "General Video (fallback from mol)"
                    )
                    return self.general_work(scene_idx)

                pdb_id = ids[0]
                pdb_path = os.path.join(self.curr_scene_dir, f"{pdb_id.lower()}.pdb")
                if not os.path.exists(pdb_path):
                    download_pdb(pdb_id, pdb_path)
                if pdb_path:
                    print(f"[DONE] {pdb_id} is saved at  {pdb_path}")
                    generate_mol_animation(pdb_path, self.curr_video_path)
                else:
                    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
                    print(f"[MANUAL] please download and generate by yourself:{url}")

                # video = VideoFileClip(self.curr_video_path)
                # video.write_videofile(self.curr_video_path)
        self.curr_audio_path = self._ensure_audio(
            self.final_plan[scene_idx]["audio_content"]
        )
        self.final_video_path = self.curr_scene_dir / "scene{}.mp4".format(scene_idx)
        if "time_cost" in plan:
            time = plan["time_cost"]
        else:
            time = "8"
        merge_video_audio(
            self.curr_video_path, self.curr_audio_path, time, self.final_video_path
        )

        # ==================== HMM³: 记录场景生成结果 ====================
        if hasattr(self, "hmm_memory"):
            try:
                from llms.memory import EpisodeMetadata
                from datetime import datetime

                episode = EpisodeMetadata(
                    scene_idx=scene_idx,
                    timestamp=datetime.now(),
                    style=plan.get("style", "Professional"),
                    duration=float(time) if time else 8.0,
                    visual_style={
                        "type": "math" if "math" in style_.lower() else "molecular",
                    },
                    audio_features={
                        "content": plan.get("audio_content", "")[:100],
                    },
                    generation_params={
                        "prompt": plan.get("prompt", "")[:200],
                        "source": plan.get("source", ""),
                        "iterations": iter,
                        "code_generated": code_str is not None,
                    },
                    quality_score=0.85 if video_success else 0.5,
                    feedback=eval_results if eval_results else "Success",
                    video_path=self.final_video_path,
                    audio_path=self.curr_audio_path,
                )
                self.hmm_memory.record_scene(episode)
            except Exception as e:
                self.workflow_logger.warning(f"Episode记录失败: {e}")

        return self.final_video_path

    def general_single_work(self, plan, eval_results=None):
        if eval_results is None:
            prompt_r = " Please use {} as the materials to depict a video scene that a diffusion model can understand and generate.".format(
                plan["prompt"]
            )
            # 直接使用 LLM 返回的文本，不需要 eval()
            plan["prompt"] = self.art_agent(
                prompt=prompt_r + "\n" + plan["prompt"],
            )
        else:
            plan["prompt"] = self.art_agent(
                prompt=eval_results + "\n" + plan["prompt"],
            )

        # 优先使用新的视频工具包
        try:
            self.workflow_logger.info("使用 VideoGenerationToolkit (Sora) 生成视频...")
            # 解析 time_cost，处理各种格式如 "8 seconds", "10s", "8 econd" 等
            time_str = plan.get("time_cost", "10")
            duration = self._parse_duration(time_str)
            video_url = self.video_toolkit.generate_video_with_sora(
                prompt=plan["prompt"],
                duration=duration,
                orientation="landscape",
                size="large",
            )
            self.workflow_logger.info(f"[OK] 视频生成成功: {video_url}")
            return video_url
        except Exception as e:
            self.workflow_logger.warning(f"VideoToolkit 失败: {e}")
            # 根据用户选择：直接跳过这个场景
            self.workflow_logger.error("场景生成失败，跳过该场景")
            return None

    def general_work(self, scene_idx):
        video_success = False
        iter = 0
        plan = self.final_plan[scene_idx]
        eval_results = None
        self.final_video_path = self.curr_scene_dir / "scene{}.mp4".format(scene_idx)
        self.curr_video_path = self.curr_scene_dir / "video.mp4"
        self.curr_audio_path = self._ensure_audio(plan["audio_content"])
        if os.path.exists(self.curr_video_path):
            video_path = self.curr_video_path
            pass
        else:
            while not video_success and iter < self.max_generate_iteration:
                video_path = self.curr_scene_dir / "test{}.mp4".format(iter)
                if not os.path.exists(video_path):
                    video_url = self.general_single_work(plan, eval_results)
                    if video_url is None:
                        self.workflow_logger.warning(
                            f"Video generation failed or timed out for scene {scene_idx}, iteration {iter}"
                        )
                        iter += 1
                        continue  # 跳过本次迭代，尝试下一次
                    try:
                        video_path = download_file(video_url, video_path)
                    except Exception as e:
                        self.workflow_logger.error(f"Failed to download video: {e}")
                        iter += 1
                        continue
                video_success, eval_results = self.video_evaluate_by_mllm(
                    plan, video_path, type="video"
                )
                iter += 1
        # 检查视频是否成功生成
        if not video_success and not os.path.exists(video_path):
            self.workflow_logger.error(f"场景 {scene_idx} 视频生成失败，跳过合并")
            return None

        if "time_cost" in plan:
            time = plan["time_cost"]
        else:
            time = "8"
        merge_video_audio(video_path, self.curr_audio_path, time, self.final_video_path)

        # ==================== HMM³: 记录场景生成结果 ====================
        if hasattr(self, "hmm_memory"):
            try:
                from llms.memory import EpisodeMetadata
                from datetime import datetime

                episode = EpisodeMetadata(
                    scene_idx=scene_idx,
                    timestamp=datetime.now(),
                    style=plan.get("style", "Unknown"),
                    duration=float(time) if time else 8.0,
                    visual_style={},  # TODO: 可以添加视觉特征提取
                    audio_features={
                        "content": plan.get("audio_content", "")[:100],  # 前100字符
                    },
                    generation_params={
                        "prompt": plan.get("prompt", "")[:200],  # 前200字符
                        "source": plan.get("source", ""),
                        "iterations": iter,
                    },
                    quality_score=0.85 if video_success else 0.5,  # 简化评分
                    feedback=eval_results if eval_results else "Success",
                    video_path=self.final_video_path,
                    audio_path=self.curr_audio_path,
                )
                self.hmm_memory.record_scene(episode)
            except Exception as e:
                self.workflow_logger.warning(f"Episode记录失败: {e}")

        return self.final_video_path

    def captioning_single_work(self, plan, eval_results=None):
        if eval_results is None:
            # 使用 get 方法避免 KeyError，如果 scenario 不存在则使用 prompt 作为后备
            scenario = plan.get("scenario", plan.get("prompt", ""))
            prompt_r = " Please use {} and {} as the materials to depict a image scene that a diffusion model can understand and generate. Return the prompt ONLY".format(
                scenario, plan.get("prompt", "")
            )
            # 直接使用 LLM 返回的文本，不需要 eval()
            plan["prompt"] = self.art_agent(
                prompt=prompt_r + "\n" + plan.get("prompt", ""),
            )
        else:
            plan["prompt"] = self.art_agent(
                prompt=eval_results
                + "\n"
                + "\n"
                + "Please provide new prompt to depict a image scene. Be relative to"
                + plan.get("prompt", "")
                + "Return the prompt ONLY.",
            )

        # 优先使用新的图像工具包
        try:
            self.workflow_logger.info(
                "使用 ImageGenerationToolkit (NanoBanana) 生成图像..."
            )
            image_url = self.image_toolkit.generate_image(
                prompt=plan.get("prompt", ""), size="16x9", quality="low"
            )
            self.workflow_logger.info(f"[OK] 图像生成成功: {image_url}")
            return image_url
        except Exception as e:
            self.workflow_logger.warning(f"ImageToolkit 失败: {e}")
            # 根据用户选择：直接跳过这个场景
            self.workflow_logger.error("图像场景生成失败，跳过该场景")
            return None

    def captioning_work(self, scene_idx):
        video_success = False
        iter = 0
        plan = self.final_plan[scene_idx]
        eval_results = None

        self.curr_image_path = self.curr_scene_dir / "image.png"
        self.curr_audio_path = self._ensure_audio(plan["audio_content"])
        if os.path.exists(self.curr_image_path):
            image_path = self.curr_image_path
        else:
            while not video_success and iter < self.max_generate_iteration:
                image_path = self.curr_scene_dir / "test{}.png".format(iter)
                if not os.path.exists(image_path):
                    image_url = self.captioning_single_work(plan, eval_results)
                    image_path = download_file(image_url, image_path)
                video_success, eval_results = self.video_evaluate_by_mllm(
                    plan, [image_path], type="image"
                )
                iter += 1
            with Image.open(image_path) as img:
                img.save(self.curr_image_path)
            image_path = self.curr_image_path

        self.final_video_path = self.curr_scene_dir / "scene{}.mp4".format(scene_idx)
        if "time_cost" in plan:
            time = plan["time_cost"]
        else:
            time = "8"
        image_to_video(image_path, self.curr_audio_path, time, self.final_video_path)

        # ==================== HMM³: 记录场景生成结果 ====================
        if hasattr(self, "hmm_memory"):
            try:
                from llms.memory import EpisodeMetadata
                from datetime import datetime

                episode = EpisodeMetadata(
                    scene_idx=scene_idx,
                    timestamp=datetime.now(),
                    style=plan.get("style", "Captioning"),
                    duration=float(time) if time else 8.0,
                    visual_style={
                        "type": "image-to-video",
                    },
                    audio_features={
                        "content": plan.get("audio_content", "")[:100],
                    },
                    generation_params={
                        "prompt": plan.get("prompt", "")[:200],
                        "source": plan.get("source", ""),
                        "scenario": plan.get("scenario", "")[:100],
                        "iterations": iter,
                    },
                    quality_score=0.85 if video_success else 0.5,
                    feedback=eval_results if eval_results else "Success",
                    video_path=self.final_video_path,
                    audio_path=self.curr_audio_path,
                )
                self.hmm_memory.record_scene(episode)
            except Exception as e:
                self.workflow_logger.warning(f"Episode记录失败: {e}")

        return self.final_video_path

    def slides_single_work(self, scene_idx, plan, image_path, eval_results=None):
        if eval_results is None and (os.path.exists(image_path) is False):
            # Get available figures and tables from content
            available_figures = [f.get("id", "") for f in self.content_figures]
            available_tables = [t.get("id", "") for t in self.content_tables]

            prompt_r = (
                f"Please return the type and identifying information of '{plan['source']}' from the article.\n"
                f"Available figures: {', '.join(available_figures[:15])}{'...' if len(available_figures) > 15 else ''}\n"
                f"Available tables: {', '.join(available_tables[:15])}{'...' if len(available_tables) > 15 else ''}\n\n"
                "Return a dict: {{'type': TABLE/IMAGE, 'id': STR, 'caption': STR}}\n"
                "where:\n"
                "- 'type' is TABLE or IMAGE\n"
                "- 'id' is the exact ID from the available list above (e.g., 'Fig. 1', 'Extended Data Fig. 3', 'Table 2', 'Extended Data Table 1')\n"
                "- 'caption' is the table/figure caption or title text (if available)\n"
                "IMPORTANT: Use the exact ID format as shown in the available list. For extended data figures, include 'Extended Data' in the ID.\n"
                "Example: {{'type': 'IMAGE', 'id': 'Extended Data Fig. 3', 'caption': 'Functional expression and substrate specificity'}}"
            )
            # 直接使用 LLM 返回的文本，让 _load_json_dict 处理 JSON 解析
            crop_dict = self.planner(
                prompt=prompt_r,
                content_source=self.content_source,
                content_text=self.content_text,
            )
            result = _load_json_dict(crop_dict)

            # 处理多元素情况：支持三种格式
            if isinstance(result, list):
                # 列表格式：[{"type": "TABLE", "number": 2}, ...]
                result = result[0]
                self.workflow_logger.info(
                    f"Multiple sources (list format), using first: {result}"
                )
            elif "type" not in result:
                # 嵌套字典格式：{"Figure 1": {"type": "IMAGE", "number": 1}, ...}
                first_key = list(result.keys())[0]
                result = result[first_key]
                self.workflow_logger.info(
                    f"Multiple sources (dict format), using first: {first_key}"
                )

            # 提取caption信息（如果有）
            element_caption = result.get("caption", "")

            # Use 'id' if available, otherwise fallback to 'number'
            element_id = result.get("id")
            if not element_id and "number" in result:
                # Fallback: construct ID from number
                element_id = f"{result['type']} {result['number']}"

            image_path = get_specific_element(
                self.content_source,
                result["type"],
                element_id,
                image_path,
                expected_caption=element_caption,
            )

        else:
            if not eval_results:
                eval_results = ""
            # 直接使用 LLM 返回的文本，不需要 eval()
            self.final_plan[scene_idx]["prompt"] = self.planner(
                prompt="With this reason"
                + eval_results
                + "Provide a better prompt"
                + eval_results
                + "\n Old prompt is"
                + plan["prompt"]
                + "\n RETURN new prompt ***ONLY***",
                content_source=self.content_source,
                content_text=self.content_text,
            )

        return image_path

    def slides_work(self, scene_idx):
        video_success = False
        iter = 0
        image_path = self.curr_scene_dir / "image{}.png".format(iter)
        plan = self.final_plan[scene_idx]
        eval_results = None
        self.final_video_path = self.curr_scene_dir / "scene{}.mp4".format(scene_idx)
        self.curr_image_path = self.curr_scene_dir / "image.png"
        self.curr_audio_path = self._ensure_audio(plan["audio_content"])
        if os.path.exists(self.curr_image_path):
            image_path = self.curr_image_path
            pass
        else:
            while not video_success and iter < self.max_generate_iteration:
                image_path = self.curr_scene_dir / "image{}.png".format(0)
                try:
                    image_path = self.slides_single_work(
                        scene_idx, plan, image_path, eval_results
                    )

                    # 检查图片是否成功生成
                    if image_path is None or not os.path.exists(image_path):
                        self.workflow_logger.warning(
                            f"Image not generated: {image_path}, skipping evaluation"
                        )
                        iter += 1
                        continue
                except (FileNotFoundError, Exception) as e:
                    self.workflow_logger.error(f"Failed to generate image: {e}")
                    iter += 1
                    continue

                video_success, eval_results = self.video_evaluate_by_mllm(
                    plan, [image_path], type="image"
                )
                iter += 1
            # with Image.open(self.curr_image_path) as img:
            # img.save(self.curr_image_path)

            # 检查 image_path 是否存在
            if image_path is None or not os.path.exists(image_path):
                self.workflow_logger.warning(
                    "Slide image generation failed after retries (Target not found). Falling back to General Video generation."
                )
                # 降级为 General Video
                # 修改 plan 中的 style 以便记录（可选）
                self.final_plan[scene_idx]["style"] = "general (fallback from slides)"
                return self.general_work(scene_idx)

            self.curr_image_path = create_ppt_style_image(
                image_path, plan["prompt"], self.curr_image_path
            )

        if "time_cost" in plan:
            time = plan["time_cost"]
        else:
            time = "8"
        image_to_video(
            self.curr_image_path, self.curr_audio_path, time, self.final_video_path
        )
        return self.final_video_path

    def video_evaluate_by_mllm(self, plan, video_path, type="video"):
        if type == "video":
            img_list = extract_key_frames(video_path)
        elif type == "image":
            img_list = image_to_images(video_path)
        else:
            img_list = None
        if "general" in plan["style"].lower():
            prompt_e = plan["prompt"] + " \n " + prompts.gen_vis_eval
        elif "professional" in plan["style"].lower():
            prompt_e = (
                plan["scenario"]
                + " \n "
                + plan["prompt"]
                + " \n "
                + prompts.pro_vis_eval
            )
        elif "captioning" in plan["style"].lower():
            prompt_e = prompts.gen_vis_eval
        elif "slides" in plan["style"].lower():
            prompt_e = prompts.slides_vis_eval + plan["prompt"]
        else:
            print("error: Please check the style file of" + plan["scenario"])
        # 直接使用 LLM 返回的文本，不需要 eval()
        eval_results = self.evaluator(
            prompt=prompt_e,
            img_path=img_list,
        )
        success = classify_response(eval_results)
        return success, eval_results

    def setting_plan_format(self, plan, step="low"):
        if step == "high":
            base_prompt = prompts.high_plan_format_prompt + " \n " + plan
        else:
            base_prompt = plan + " \n " + prompts.low_plan_format_prompt

        max_retries = 3
        for i in range(max_retries):
            if i > 0:
                print(f"JSON parsing failed, retrying... ({i}/{max_retries})")
                prompt = (
                    base_prompt
                    + "\n\nIMPORTANT: The previous output was not valid JSON. Please ensure you output ONLY valid JSON, with no markdown formatting, no trailing commas, and proper escaping. DO NOT output a Markdown table."
                )
            else:
                prompt = base_prompt

            response_str = self.planner(
                prompt=prompt,
                content_text=self.content_text,
            )

            # 使用 json.loads 替代 eval
            import json
            import re

            # 提取 JSON（移除 markdown 代码块标记，但不替换引号！）
            cleaned = re.sub(r"```(?:json)?\s*", "", response_str)
            cleaned = re.sub(r"\s*```", "", cleaned)
            cleaned = cleaned.strip()

            try:
                plan_legal = json.loads(cleaned)
            except json.JSONDecodeError as e:
                self.workflow_logger.warning(
                    f"JSON parsing failed: {e}, trying to fix..."
                )
                # 只移除尾随逗号，不替换引号（因为文本中可能有 robot's 这样的缩写）
                cleaned = re.sub(r",\s*}", "}", cleaned)
                cleaned = re.sub(r",\s*]", "]", cleaned)
                try:
                    plan_legal = json.loads(cleaned)
                except json.JSONDecodeError as e2:
                    self.workflow_logger.error(f"JSON parsing still failed: {e2}")
                    if i == max_retries - 1:
                        raise
                    continue

            # 尝试解析
            if step == "low":
                try:
                    parsed_json = _load_json_dict(plan_legal)
                    if parsed_json:
                        # 修复多选 Style 的问题 (针对正常解析的情况)
                        if "," in parsed_json.get("style", ""):
                            parsed_json["style"] = (
                                parsed_json["style"].split(",")[0].strip()
                            )

                        self.final_plan[self.scene_idx] = parsed_json
                        return plan_legal
                except ValueError as e:
                    # 如果是最后一次重试，或者是解析失败，尝试使用正则强制提取
                    print(f"JSON parsing failed ({i + 1}/{max_retries}): {e}")

                    # 正则降级解析策略
                    try:
                        print("Attempting regex fallback extraction...")
                        fallback_plan = {}
                        fields = [
                            "scenario",
                            "time_cost",
                            "audio_content",
                            "style",
                            "source",
                            "prompt",
                        ]
                        for field in fields:
                            # 尝试匹配 "field": "value" 或 "field": 'value'
                            pattern = rf'"{field}"\s*:\s*(?:"([^"]*)"|\'([^\']*)\')'
                            match = re.search(pattern, plan_legal, re.DOTALL)
                            if match:
                                fallback_plan[field] = (
                                    match.group(1)
                                    if match.group(1) is not None
                                    else match.group(2)
                                )
                            else:
                                # 尝试匹配未加引号的键
                                pattern = rf'{field}\s*:\s*(?:"([^"]*)"|\'([^\']*)\')'
                                match = re.search(pattern, plan_legal, re.DOTALL)
                                if match:
                                    fallback_plan[field] = (
                                        match.group(1)
                                        if match.group(1) is not None
                                        else match.group(2)
                                    )

                        # 检查是否至少提取到了部分关键信息
                        if (
                            "prompt" in fallback_plan
                            or "audio_content" in fallback_plan
                        ):
                            print(f"Regex fallback successful: {fallback_plan.keys()}")
                            # 补全缺失字段
                            for field in fields:
                                if field not in fallback_plan:
                                    fallback_plan[field] = ""

                            # 修复多选 Style 的问题
                            if "," in fallback_plan.get("style", ""):
                                fallback_plan["style"] = (
                                    fallback_plan["style"].split(",")[0].strip()
                                )

                            self.final_plan[self.scene_idx] = fallback_plan
                            # 返回构建好的 JSON 字符串
                            return json.dumps(fallback_plan)
                    except Exception as fallback_error:
                        print(f"Regex fallback failed: {fallback_error}")

                    if i == max_retries - 1:
                        print(
                            f"Failed to parse JSON after {max_retries} attempts. Last raw output:\n{plan_legal}"
                        )
                        raise e
                    continue
            else:
                return plan_legal

        return plan_legal

    def _prepare_dir(self, input_path, output_dir) -> None:
        """
        准备输出目录结构，支持时间戳分类和断点续传
        目录结构: output_dir / run_test / YYYYMMDD_HHMMSS_article_name /
        """
        article_name = input_path.name  # Use directory name as article name
        self.input_path = input_path

        # 获取调用脚本名称（例如 run_test.py -> run_test）
        import sys

        script_name = Path(sys.argv[0]).stem if sys.argv else "run"

        # 创建脚本对应的输出目录
        script_output_dir = output_dir / script_name
        script_output_dir.mkdir(parents=True, exist_ok=True)

        # 检查是否存在检查点文件（断点续传）
        checkpoint_file = script_output_dir / f".checkpoint_{article_name}.json"

        if checkpoint_file.exists():
            # 读取检查点信息
            try:
                with open(checkpoint_file, "r", encoding="utf-8") as f:
                    checkpoint_data = json.load(f)
                resume_dir = Path(checkpoint_data["work_dir"])

                if resume_dir.exists():
                    print("✓ 发现断点续传记录，继续上次的运行")
                    print(f"  上次运行时间: {checkpoint_data['timestamp']}")
                    print(f"  工作目录: {resume_dir}")
                    self.work_dir = resume_dir
                    self.resume_mode = True
                    self.last_completed_scene = checkpoint_data.get(
                        "last_completed_scene", -1
                    )
                else:
                    # 检查点目录不存在，创建新目录
                    self.work_dir = self._create_timestamped_dir(
                        script_output_dir, article_name
                    )
                    self.resume_mode = False
                    self.last_completed_scene = -1
            except Exception as e:
                print(f"⚠ 读取检查点失败: {e}，创建新的运行目录")
                self.work_dir = self._create_timestamped_dir(
                    script_output_dir, article_name
                )
                self.resume_mode = False
                self.last_completed_scene = -1
        else:
            # 没有检查点，创建新的带时间戳的目录
            self.work_dir = self._create_timestamped_dir(
                script_output_dir, article_name
            )
            self.resume_mode = False
            self.last_completed_scene = -1

        # 保存检查点文件路径
        self.checkpoint_file = checkpoint_file

        # 创建标准目录结构
        if not os.path.isdir(self.work_dir):
            self.work_dir.mkdir(parents=True)

        self.log_dir = self.work_dir / "logs"
        if not os.path.isdir(self.log_dir):
            self.log_dir.mkdir()
        self.qa_path = self.log_dir / "llm_qa.md"
        self.workflow_path = self.log_dir / "workflow.log"
        self.high_plan_path = self.log_dir / "highplan.txt"
        self.final_video_path_ = self.log_dir / "final_video.mp4"
        self.animate_path = Path("utils/math_vis.py").resolve()

        # 更新检查点
        self._save_checkpoint()

    def _create_timestamped_dir(self, base_dir: Path, article_name: str) -> Path:
        """创建带时间戳的输出目录"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        work_dir = base_dir / f"{timestamp}_{article_name}"
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"✓ 创建新的输出目录: {work_dir.name}")
        return work_dir

    def _save_checkpoint(self, last_completed_scene: int = -1):
        """保存断点续传信息"""
        checkpoint_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "work_dir": str(self.work_dir),
            "article_name": self.input_path.name,
            "last_completed_scene": last_completed_scene
            if last_completed_scene >= 0
            else self.last_completed_scene,
        }
        try:
            with open(self.checkpoint_file, "w", encoding="utf-8") as f:
                json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            if hasattr(self, "workflow_logger"):
                self.workflow_logger.warning(f"保存检查点失败: {e}")

    def _clear_checkpoint(self):
        """清除检查点（任务完成后调用）"""
        try:
            if hasattr(self, "checkpoint_file") and self.checkpoint_file.exists():
                self.checkpoint_file.unlink()
                print("✓ 任务完成，清除断点记录")
        except Exception as e:
            if hasattr(self, "workflow_logger"):
                self.workflow_logger.warning(f"清除检查点失败: {e}")

    def _load_content_from_input(self) -> None:
        """Load content from input directory (JSON + images)"""
        content_json_path = self.content_source / "content.json"

        if not content_json_path.exists():
            raise FileNotFoundError(f"Content JSON not found: {content_json_path}")

        print(f"[Preacher] Loading content from: {self.content_source.name}")
        try:
            with open(content_json_path, "r", encoding="utf-8") as f:
                content_data = json.load(f)

            # Extract text content (combine abstract, text, and methods)
            self.content_text = ""
            if content_data.get("content"):
                self.content_text += content_data["content"]

            # Store figures and tables info
            self.content_figures = content_data.get("figures", [])
            self.content_tables = content_data.get("tables", [])

            # Store images list (for compatibility)
            self.content_images = []
            for fig in self.content_figures:
                self.content_images.append(
                    {
                        "path": str(self.content_source / fig["path"]),
                        "caption": fig.get("caption", ""),
                        "id": fig.get("id", ""),
                    }
                )
            for table in self.content_tables:
                self.content_images.append(
                    {
                        "path": str(self.content_source / table["path"]),
                        "caption": table.get("caption", ""),
                        "id": table.get("id", ""),
                    }
                )

            # Store metadata
            self.article_title = content_data.get("title", "")
            self.article_url = content_data.get("url", "")
            self.article_authors = content_data.get("authors", [])

            print(f"  Title: {self.article_title}")
            print(f"  Text: {len(self.content_text):,} chars")
            print(f"  Figures: {len(self.content_figures)}")
            print(f"  Tables: {len(self.content_tables)}")

        except Exception as e:
            print(f"  Error loading content: {e}")
            raise
