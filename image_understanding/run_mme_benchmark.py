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
import os
import time
from tqdm import tqdm
import torch
import base64
from PIL import Image


from camel.agents import ChatAgent, TaskPlannerAgent, RoleAssignmentAgent
from camel.messages import BaseMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType
from camel.toolkits import ImageAnalysisToolkit
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("QWEN_API_KEY")


class QwenVLMaxWithCAMEL:
    def __init__(self):
        # 创建基础模型
        self.model = ModelFactory.create(
            model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
            model_type="qwen-vl-max",
            url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=api_key,
        )

        # 初始化工具包
        self.toolkit = ImageAnalysisToolkit(model=self.model)
        self.tools = self.toolkit.get_tools()
        print(f"✅ ImageAnalysisToolkit 加载成功，找到 {len(self.tools)} 个工具")

        # 缓存机制：避免重复转换同一张图片
        self._image_cache = {}  # {image_path: base64_data_uri}
        self._current_image_path = None
        self._current_data_uri = None  # 当前图片的data URI

        # 任务类型策略映射
        self._task_strategies = self._initialize_task_strategies()

        # 当前任务类型和对应的任务规划、专家角色
        self._current_task_type = None
        self._task_plans = {}  # 缓存任务规划结果
        self._task_roles = {}  # 缓存任务特定的专家角色

        # 初始化CAMEL代理
        self._role_assignment_agent = RoleAssignmentAgent(model=self.model)
        self._task_planner_agent = TaskPlannerAgent(
            model=self.model, output_language="中文"
        )

        self.generation_config = type("Config", (), {})()
        self.generation_config.top_p = 0.01

    def _initialize_task_strategies(self):
        """初始化不同任务类型的分析策略"""
        strategies = {
            "OCR": {
                "task_description": "你是一个ocr图像理解任务助手，能够准确提取图片中的英文字母和数字",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "分析图像场景和情境",
                    "深度理解图像内容",
                    "注意相似字母区分",
                    "忽略换行符和空格",
                    "忽略单词顺序",
                ],
            },
            "artwork": {
                "task_description": "你是一个artwork图像理解助手，请根据所给的艺术作品类图片和问题作答。对给定的图片进行全面的视觉理解，请不要添加自己的幻想部分，而是基于所给图片内容。每张图片会有两个相关的问题，回答必须仅限于yes或no这两个答案，注意一张图片的两个问题非常相似，请仔细辨别，不要给出自相矛盾的答案",
                "key_focus": [""],
            },
            "count": {
                "task_description": "你是一个count图像理解助手，回答一些关于图片中的某个物体有几个的问题",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "分析图像场景和情境",
                    "深度理解图像内容",
                ],
            },
            "color": {
                "task_description": "你是一个颜色识别助手，负责识别和分析图像中某种物体的颜色信息，不需要特别精确的颜色，只需要看某一颜色大类即可",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "分析图像场景和情境",
                    "识别颜色",
                ],
            },
            "position": {
                "task_description": "你负责分析图像中物体间的空间位置关系。请从整体场景出发，判断并描述物体的相对方位（如前后、上下、里外、左右、远近等）。",
                "key_focus": [
                    "对象检测与识别",
                    "空间关系判断",
                    "目标检测",
                    "方位判断",
                    "分析图像场景和情境",
                    "深度理解图像内容",
                ],
            },
            "scene": {
                "task_description": "你是一个图像理解助手，整体理解图片的拍摄地点和环境类型并回答问题",
                "key_focus": ["分析图像场景和情境"],
            },
            "existence": {
                "task_description": "你是一个图像理解助手，可以判断指定物体是否存在于图像中",
                "key_focus": [""],
            },
            "celebrity": {
                "task_description": "你是一个名人识别助手，负责识别图片中红框内的名人身份，采用特别宽松的匹配标准",
                "key_focus": ["做图像中的对象检测和识别", "目标检测", "人脸识别"],
            },
            "code_reasoning": {
                "task_description": "分析提供的代码片段，理解其功能",
                "key_focus": [
                    "深度理解图像内容",
                    "编程语言逻辑理解",
                    "编程语言功能分析",
                    "编程语言识别",
                ],
            },
            "commonsense_reasoning": {
                "task_description": "你是一个常识推理助手，对给定的图片进行全面的视觉理解，请不要添加自己的幻想部分，而是基于所给图片内容。每张图片会有两个相关的问题，回答必须仅限于yes或no这两个答案，注意一张图片的两个问题非常相似，请仔细辨别，不要给出自相矛盾的答案",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "分析图像场景和情境",
                    "深度理解图像内容和情感",
                    "常识应用",
                    "逻辑推理",
                    "情境合理性判断",
                ],
            },
            "landmark": {
                "task_description": "识别地标建筑或景点，每张图片会有两个相关的问题，回答必须仅限于yes或no这两个答案，注意一张图片的两个问题非常相似，请仔细辨别，不要给出自相矛盾的答案",
                "key_focus": [""],
            },
            "numerical_calculation": {
                "task_description": "你是一个数值计算助手，负责识别图像中的数字信息并进行数学计算，你将看到问题并根据你的计算结果给出yes或no的答案",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "深度理解图像内容",
                    "数字识别",
                    "数值计算正确性",
                    "数学逻辑验证",
                ],
            },
            "posters": {
                "task_description": "你是一个poster图像识别助手，能够根据海报的视觉和文字内容回答问题",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "分析图像场景和情境",
                    "深度理解图像内容",
                ],
            },
            "text_translation": {
                "task_description": "验证文字翻译的准确性,不需要每个字都一致但不能有错误的翻译出现。每张图片会有两个相关的问题，回答必须仅限于yes或no这两个答案，注意一张图片的两个问题非常相似，请仔细辨别，不要给出自相矛盾的答案",
                "key_focus": [
                    "做图像中的对象检测和识别",
                    "分析图像场景和情境",
                    "深度理解图像内容",
                    "汉字识别",
                    "中译英翻译准确性",
                    "语义一致性",
                    "语言表达验证",
                ],
            },
        }
        return strategies

    def _get_task_strategy(self, task_type):
        """根据任务类型获取分析策略"""
        task_type_lower = task_type.lower()

        for strategy_name in self._task_strategies:
            if strategy_name.lower() in task_type_lower:
                return self._task_strategies[strategy_name]
        return {
            "task_description": "全面分析图像内容",
            "key_focus": ["内容理解", "细节分析", "整体评估"],
        }

    def _create_task_specific_roles(self, task_type):
        """使用RoleAssignmentAgent为特定任务类型创建专家角色"""
        if task_type in self._task_roles:
            return self._task_roles[task_type]

        try:
            print(f"🎭 使用RoleAssignmentAgent为任务类型 '{task_type}' 创建专家角色...")

            # 获取任务策略
            strategy = self._get_task_strategy(task_type)

            # 构建角色分配任务描述
            role_assignment_task = f"""
我们需要为图像分析任务组建专家团队。

任务类型：{task_type}
任务描述：{strategy['task_description']}
关键关注点：{', '.join(strategy['key_focus'])}

请分配3个专家角色，每个角色应该：
1. 专门针对{task_type}任务的关键需求
2. 具有明确的专业分工和职责
3. 能够协同工作完成图像分析任务
4. 确保最终回答严格限定为"yes"或"no"

请为每个专家角色提供清晰的职责描述。
"""

            # 使用RoleAssignmentAgent分配角色
            roles_dict = self._role_assignment_agent.run(
                role_assignment_task, num_roles=3
            )
            self._task_roles[task_type] = roles_dict

            print("✅ RoleAssignmentAgent完成角色分配:")
            for role_name, description in roles_dict.items():
                print(f"   👤 {role_name}: {description}")

            return roles_dict

        except Exception as e:
            print(f"⚠️ RoleAssignmentAgent角色分配失败: {str(e)}")
            # 备选方案：基于任务策略创建默认角色
            fallback_roles = self._create_fallback_roles(task_type, strategy)
            self._task_roles[task_type] = fallback_roles
            return fallback_roles

    def _create_fallback_roles(self, task_type, strategy):
        """创建备选专家角色"""
        focus_areas = strategy["key_focus"]
        role_templates = [
            f"{task_type}首席分析专家",
            f"{task_type}细节验证专家",
            f"{task_type}综合评估专家",
        ]

        fallback_roles = {}
        for i, role_name in enumerate(role_templates):
            focus_index = i % len(focus_areas)
            fallback_roles[role_name] = (
                f"负责{task_type}任务中的{focus_areas[focus_index]}分析工作"
            )

        print("⚠️ 使用备选专家角色:")
        for role_name, description in fallback_roles.items():
            print(f"   👤 {role_name}: {description}")

        return fallback_roles

    def _create_task_plan(self, task_type, roles_dict):
        """使用TaskPlannerAgent为特定任务类型和专家团队创建详细计划"""
        cache_key = f"{task_type}_{hash(frozenset(roles_dict.items()))}"

        if cache_key in self._task_plans:
            return self._task_plans[cache_key]

        try:
            print(f"📋 使用TaskPlannerAgent为任务类型 '{task_type}' 创建分析计划...")

            # 获取任务策略
            strategy = self._get_task_strategy(task_type)

            # 构建专家团队描述
            expert_team_desc = "\n".join(
                [f"- {role}: {desc}" for role, desc in roles_dict.items()]
            )

            # 构建任务规划提示
            planning_prompt = f"""
请为以下图像分析任务制定详细的分析计划：

## 任务信息
• 任务类型：{task_type}

• 任务描述：{strategy['task_description']}

• 关键关注点：{', '.join(strategy['key_focus'])}


## 专家团队
{expert_team_desc}

## 规划要求
请制定一个详细的分析流程，包括：
1. 分析步骤和顺序，充分利用专家团队的专业能力
2. 每个步骤的具体任务和负责专家
3. 专家协同工作的机制和沟通流程
4. 针对{task_type}任务的特殊注意事项
5. 质量控制和质量保证措施
6. 最终回答必须严格限定为"yes"或"no"

请确保计划针对{task_type}任务的特点进行优化，并充分利用专家团队的专业分工。
"""

            # 使用TaskPlannerAgent创建计划
            task_plan = self._task_planner_agent.run(planning_prompt)
            self._task_plans[cache_key] = task_plan

            print("✅ TaskPlannerAgent完成计划制定:")
            print(task_plan)

            return task_plan

        except Exception as e:
            print(f"⚠️ TaskPlannerAgent计划制定失败: {str(e)}")
            # 返回基于专家团队的默认计划
            default_plan = self._create_fallback_plan(task_type, roles_dict, strategy)
            self._task_plans[cache_key] = default_plan
            return default_plan

    def _create_fallback_plan(self, task_type, roles_dict, strategy):
        """创建备选任务计划"""
        roles_list = list(roles_dict.items())

        default_plan = f"""
{task_type}任务分析计划（专家团队协作方案）：

## 分析流程
1. 初步图像扫描阶段（由{roles_list[0][0]}负责）
   • 整体图像内容理解

   • 关键特征初步识别

   • {strategy['key_focus'][0] if strategy['key_focus'] else "基础分析"}


2. 详细分析阶段（由{roles_list[1][0]}负责）
   • 细节特征深入分析

   • {strategy['key_focus'][1] if len(strategy['key_focus']) > 1 else "详细验证"}

   • 准确性验证


3. 综合验证阶段（由{roles_list[2][0]}负责）
   • 综合分析结果

   • 最终答案验证

   • 质量保证


4. 团队协作决策
   • 专家意见汇总

   • 最终"yes"或"no"决策


## 专家职责分工
{chr(10).join([f'- {role}: {desc}' for role, desc in roles_dict.items()])}

## 特别注意事项
• 答案必须严格基于图像内容

• 最终回答限定为"yes"或"no"

• 确保分析过程符合{task_type}任务要求

"""
        print("⚠️ 使用备选分析计划")
        return default_plan

    def _create_fresh_agent(
        self, system_message="你是一个专业的图像理解问题回答的助手"
    ):
        """为每个问题创建新的对话代理，避免上下文积累"""
        return ChatAgent(
            system_message=system_message,
            model=self.model,
            tools=self.tools,
            output_language="中文",
        )

    def _load_image_to_cache(self, image_path):
        """加载图片到缓存，如果已存在则直接返回"""
        try:
            # 检查是否已经加载了相同的图片
            if image_path == self._current_image_path and self._current_data_uri:
                print(f"♻️ 使用已加载的图片: {image_path}")
                return self._current_data_uri

            # 检查缓存
            if image_path in self._image_cache:
                print(f"♻️ 从缓存加载图片: {image_path}")
                self._current_image_path = image_path
                self._current_data_uri = self._image_cache[image_path]
                return self._current_data_uri

            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图片文件不存在: {image_path}")

            print(f"🖼️ 首次加载图片到缓存: {image_path}")
            with open(image_path, "rb") as image_file:
                base64_data = base64.b64encode(image_file.read()).decode("utf-8")

            # 获取图片格式
            try:
                with Image.open(image_path) as img:
                    format = img.format.lower()
                    if format == "jpeg":
                        format = "jpg"
            except Exception:
                format = "jpg"

            # 创建正确的data URI格式
            data_uri = f"data:image/{format};base64,{base64_data}"

            # 存入缓存和当前状态
            self._image_cache[image_path] = data_uri
            self._current_image_path = image_path
            self._current_data_uri = data_uri

            print(
                f"✅ 成功转换并缓存图片: {image_path} -> 格式: {format}, 大小: {len(base64_data)} 字符"
            )
            return data_uri

        except Exception as e:
            print(f"❌ 图片加载失败: {str(e)}")
            return None

    def _get_task_specific_guidance(self, task_type, task_plan, roles_dict):
        """根据任务类型、计划和专家团队生成特定的指导"""
        strategy = self._get_task_strategy(task_type)

        # 构建专家团队描述
        expert_team_desc = "\n".join(
            [f"- {role}: {desc}" for role, desc in roles_dict.items()]
        )

        guidance = f"""
# 任务类型专项指导（由CAMEL代理生成）

## 任务基本信息
• 任务类型: {task_type}

• 任务描述: {strategy['task_description']}

• 关键关注点: {', '.join(strategy['key_focus'])}


## 专家团队（由RoleAssignmentAgent分配）
{expert_team_desc}

## 分析计划（由TaskPlannerAgent制定）
{task_plan}

## 核心要求
1. 答案必须严格限定为"yes"或"no"
2. 基于图像真实内容，不添加幻想内容
3. 充分利用专家团队的专业分工
4. 严格遵循分析计划的步骤和要求
5. 针对{task_type}任务的特点进行重点分析
"""
        return guidance

    def _multi_agent_analysis_optimized(self, image_path, question, task_type):
        """
        使用CAMEL代理的优化多智能体分析
        """
        print(f"🎯 开始CAMEL多智能体分析: {os.path.basename(image_path)} - {task_type}")

        # 设置当前任务类型
        self._current_task_type = task_type

        try:
            # 第一步：使用RoleAssignmentAgent创建任务特定的专家角色
            roles_dict = self._create_task_specific_roles(task_type)

            # 第二步：使用TaskPlannerAgent基于专家团队创建任务计划
            task_plan = self._create_task_plan(task_type, roles_dict)
            strategy = self._get_task_strategy(task_type)

            print(f"📋 应用CAMEL生成的任务策略: {strategy['task_description']}")

            # 预加载图片到缓存
            print(f"🖼️ 预加载图片到缓存: {image_path}")
            data_uri = self._load_image_to_cache(image_path)
            if not data_uri:
                raise ValueError(f"图片加载失败: {image_path}")

            expert_responses = {}

            # 第三步：各专家分别分析
            for role_name, role_desc in roles_dict.items():
                try:
                    print(f"   👨💼 {role_name} 正在分析...")

                    # 为每个专家创建任务特定的系统提示
                    expert_system_message = f"""你是{role_name}，{role_desc}。

当前正在执行{task_type}任务的分析工作，请严格按照CAMEL生成的分析计划进行专业分析。

## 任务专项指导
{self._get_task_specific_guidance(task_type, task_plan, roles_dict)}

请基于以上指导，从您的专业角度进行分析，答案必须是yes或no。"""

                    expert_agent = self._create_fresh_agent(expert_system_message)

                    # 创建分析提示
                    analysis_prompt = f"""
## 分析任务
问题：{question}

## 您的专业职责
{role_desc}

## 任务专项指导
请根据CAMEL生成的分析计划进行专业分析，确保回答准确。

请给出您的专业分析：
"""

                    # 使用已缓存的图片数据URI
                    user_msg = BaseMessage.make_user_message(
                        role_name=role_name,
                        content=analysis_prompt,
                        image_list=[data_uri],
                        image_detail="high",
                    )

                    response = expert_agent.step(user_msg)
                    expert_responses[role_name] = response.msgs[0].content
                    print(f"   ✅ {role_name} 分析完成")

                except Exception as e:
                    print(f"   ⚠️ {role_name}分析失败: {str(e)}")
                    expert_responses[role_name] = f"{role_name}分析暂不可用"

            # 第四步：项目经理综合各专家意见
            try:
                print("   👨💼 项目经理正在综合各专家意见...")

                project_manager_system = f"""你是项目经理，需要综合各专家意见给出最终分析报告。

## 当前任务类型：{task_type}

## 专家团队
{chr(10).join([f'- {role}: {desc}' for role, desc in roles_dict.items()])}

## 任务专项指导
{self._get_task_specific_guidance(task_type, task_plan, roles_dict)}

请严格按照CAMEL生成的任务规划协调各专家意见，确保最终回答符合要求。
答案必须是yes或no的其中一个，不要添加额外解释。"""

                project_manager_agent = self._create_fresh_agent(project_manager_system)

                summary_prompt = f"""
## 任务综合报告要求
任务类型：{task_type}
问题：{question}

## 专家分析结果
{chr(10).join([f'- {role}: {response}' for role, response in expert_responses.items()])}

## 综合指导
请根据以下CAMEL生成的任务规划进行最终综合：
{task_plan}

关键要求：
1. 严格遵循{task_type}任务的分析重点
2. 确保答案基于图像真实内容
3. 充分利用专家团队的专业意见
4. 最终答案必须是yes或no的其中一个

请给出综合判断："""

                # 使用已缓存的图片数据URI
                summary_msg = BaseMessage.make_user_message(
                    role_name="项目经理",
                    content=summary_prompt,
                    image_list=[data_uri],
                    image_detail="high",
                )

                final_response = project_manager_agent.step(summary_msg)
                final_answer = final_response.msgs[0].content.strip()

                # 提取最终的yes/no答案
                cleaned_answer = self._extract_final_answer(final_answer)
                print(f"   ✅ 项目经理综合完成: {cleaned_answer}")
                return cleaned_answer

            except Exception as e:
                print(f"   ⚠️ 综合分析失败，使用专家共识: {str(e)}")
                return self._extract_consensus_from_experts(expert_responses, task_type)

        except Exception as e:
            print(f"❌ 多智能体分析错误: {str(e)}")
            return self._fallback_analysis(image_path, question, task_type)

    def _extract_final_answer(self, answer_text):
        """从回答文本中提取最终的yes/no答案"""
        answer_lower = answer_text.lower()

        if (
            "yes" in answer_lower
            or "是" in answer_lower
            or "对的" in answer_lower
            or "正确" in answer_lower
        ):
            return "yes"
        elif (
            "no" in answer_lower
            or "否" in answer_lower
            or "不对" in answer_lower
            or "错误" in answer_lower
        ):
            return "no"
        else:
            return answer_text[:100].strip()

    def _extract_consensus_from_experts(self, expert_responses, task_type):
        """从专家回答中提取共识"""
        try:
            yes_count = 0
            no_count = 0

            for response in expert_responses.values():
                content_lower = response.lower()
                if any(word in content_lower for word in ["yes", "是", "对的", "正确"]):
                    yes_count += 1
                elif any(
                    word in content_lower for word in ["no", "否", "不对", "错误"]
                ):
                    no_count += 1

            if yes_count > no_count:
                return "yes"
            elif no_count > yes_count:
                return "no"
            else:
                return "不确定"

        except Exception:
            return "分析失败"

    def _fallback_analysis(self, image_path, question, task_type):
        """回退分析方案"""
        try:
            print("尝试使用基础模型直接分析...")
            data_uri = self._load_image_to_cache(image_path)
            if not data_uri:
                return "图片加载失败"

            direct_agent = self._create_fresh_agent(
                f"请根据{task_type}任务的要求直接分析图片。答案必须是yes或no。"
            )

            direct_prompt = f"""
任务类型：{task_type}
问题：{question}

请直接分析并回答，答案必须是yes或no：
"""

            direct_msg = BaseMessage.make_user_message(
                role_name="直接分析师",
                content=direct_prompt,
                image_list=[data_uri],
                image_detail="high",
            )

            direct_response = direct_agent.step(direct_msg)
            return self._extract_final_answer(direct_response.msgs[0].content)

        except Exception as e:
            return f"分析错误: {str(e)}"

    def clear_image_cache(self, image_path=None):
        """清理图片缓存"""
        if image_path:
            if image_path in self._image_cache:
                del self._image_cache[image_path]
                print(f"🧹 清理图片缓存: {image_path}")
            if image_path == self._current_image_path:
                self._current_image_path = None
                self._current_data_uri = None
        else:
            self._image_cache.clear()
            self._current_image_path = None
            self._current_data_uri = None
            print("🧹 清理所有图片缓存")

    def _test_image_loading(self, image_path):
        """测试图片加载功能"""
        print(f"🔍 测试图片加载: {image_path}")
        try:
            data_uri = self._load_image_to_cache(image_path)
            if data_uri:
                print("✅ 图片加载测试成功")
                return True
            else:
                print("❌ 图片加载测试失败")
                return False
        except Exception as e:
            print(f"❌ 图片加载测试失败: {str(e)}")
            return False

    def chat(self, query, history=None, task_type="general"):
        try:
            # 解析query，提取图片路径和问题
            if "<img>" in query and "</img>" in query:
                img_start = query.find("<img>") + 5
                img_end = query.find("</img>")
                image_path = query[img_start:img_end].strip()
                question = query[img_end + 6 :].strip()
            else:
                parts = query.split("\n")
                if len(parts) >= 2:
                    image_path = parts[0].strip()
                    question = "\n".join(parts[1:]).strip()
                else:
                    image_path = None
                    question = query.strip()

            print(f"🔍 解析结果 - 任务类型: {task_type}, 图片路径: {image_path}")

            # 检查图片是否存在
            if image_path and not os.path.exists(image_path):
                print(f"⚠️ 图片不存在: {image_path}")
                return f"错误：图片文件不存在 - {image_path}", []

            # 检查图片路径变化
            if image_path and image_path != self._current_image_path:
                print(
                    f"🔄 检测到图片路径变化: {self._current_image_path} -> {image_path}"
                )
                if self._current_image_path:
                    self.clear_image_cache(self._current_image_path)
                self._current_image_path = image_path
                self._current_data_uri = None

            # 处理分析
            if image_path:
                if not self._test_image_loading(image_path):
                    print("❌ 图片加载测试失败，使用纯文本分析")
                    text_agent = self._create_fresh_agent(
                        f"请基于{task_type}任务的要求分析问题"
                    )
                    text_msg = BaseMessage.make_user_message(
                        role_name="用户",
                        content=f"任务类型: {task_type}\n问题：{question}（图片加载失败）",
                    )
                    text_response = text_agent.step(text_msg)
                    response = text_response.msgs[0].content
                else:
                    # 使用CAMEL多智能体分析
                    response = self._multi_agent_analysis_optimized(
                        image_path, question, task_type
                    )
            else:
                # 纯文本问题
                text_agent = self._create_fresh_agent(
                    f"请基于{task_type}任务的要求回答问题"
                )
                text_msg = BaseMessage.make_user_message(
                    role_name="用户", content=f"任务类型: {task_type}\n问题: {question}"
                )
                text_response = text_agent.step(text_msg)
                response = text_response.msgs[0].content

            return response, []

        except Exception as e:
            print(f"❌ chat方法错误: {str(e)}")
            return f"错误：{str(e)}", []


model = QwenVLMaxWithCAMEL()
print("初始化完成，准备开始MME评估")


# ==================== MME评估执行部分 ====================
root = "/path/to/your_root"
output = "/path/to/your_output"
os.makedirs(output, exist_ok=True)
print(f"输入目录: {root}")
print(f"输出目录: {output}")

file_list = [f for f in os.listdir(root) if f.endswith(".txt") and "xxx" in f.upper()]
print(f"找到 {len(file_list)} 个评估文件")

total_processed = 0
total_errors = 0


for filename in file_list:
    print(f"\n🔍 正在处理: {filename}")

    task_type = filename.replace(".txt", "")
    category_name = task_type

    input_file = os.path.join(root, filename)
    output_file = os.path.join(output, filename)

    with open(input_file, "r", encoding="utf-8") as fin, open(
        output_file, "w", encoding="utf-8"
    ) as fout:
        lines = fin.read().splitlines()
        print(f"📊 任务类型 {task_type} 有 {len(lines)} 个样本")

        processed_count = 0
        error_count = 0
        category_start_time = time.time()

        for i, line in enumerate(tqdm(lines, desc=f"处理{task_type}")):
            try:
                img, question, gt = line.strip().split("\t")
                img_path = os.path.join("images", category_name, img)

                if not os.path.exists(img_path):
                    print(f"⚠️ 图片不存在: {img_path}")
                    error_count += 1
                    continue

                # 记录单个问题开始时间
                question_start_time = time.time()

                # 使用伪大模型的chat接口，传入任务类型
                query = f"<img>{img_path}</img>\n{question}"
                response, _ = model.chat(query, history=None, task_type=task_type)

                # 计算单个问题处理时间
                question_time = time.time() - question_start_time
                print(f"⏱️ 问题 {i + 1} 处理时间: {question_time:.1f}秒")

                # 写入结果
                print(img, question, gt, response, sep="\t", file=fout)
                processed_count += 1
                total_processed += 1

                # 定期清理内存
                if processed_count % 3 == 0:
                    print("🧹 定期清理内存...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except Exception as e:
                print(f"❌ 处理错误: {str(e)}")
                error_count += 1
                total_errors += 1
                continue

        model.clear_image_cache()

        category_time = time.time() - category_start_time
        avg_time = category_time / len(lines) if lines else 0
        print(
            f"✅ {task_type} 完成: 成功{processed_count}, 失败{error_count}, 平均时间: {avg_time:.1f}秒/条"
        )

print(f"\n🎉 所有评估完成！总计: 成功{total_processed}, 失败{total_errors}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print("🧹 GPU内存已清理")
