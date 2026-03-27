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
        # Create the base model
        self.model = ModelFactory.create(
            model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
            model_type="qwen-vl-max",
            url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=api_key,
        )

        # Initialize the toolkit
        self.toolkit = ImageAnalysisToolkit(model=self.model)
        self.tools = self.toolkit.get_tools()
        print(
            f"ImageAnalysisToolkit loaded successfully, found {len(self.tools)} tools"
        )

        # Caching mechanism: avoid converting the same image repeatedly
        self._image_cache = {}  # {image_path: base64_data_uri}
        self._current_image_path = None
        self._current_data_uri = None  # data URI of the current image

        # Mapping of task type to strategy
        self._task_strategies = self._initialize_task_strategies()

        # Current task type and corresponding task plan, expert roles
        self._current_task_type = None
        self._task_plans = {}  # Cache for task planning results
        self._task_roles = {}  # Cache for task-specific expert roles

        # Initialize CAMEL agents
        self._role_assignment_agent = RoleAssignmentAgent(model=self.model)
        self._task_planner_agent = TaskPlannerAgent(
            model=self.model, output_language="English"
        )

        self.generation_config = type("Config", (), {})()
        self.generation_config.top_p = 0.01

    def _initialize_task_strategies(self):
        """Initialize analysis strategies for different task types"""
        strategies = {
            "OCR": {
                "task_description": "You are an OCR image understanding assistant, able to accurately extract English letters and numbers from images.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Analyze image scenes and contexts",
                    "Deeply understand image content",
                    "Pay attention to distinguishing similar letters",
                    "Ignore newlines and spaces",
                    "Ignore word order",
                ],
            },
            "artwork": {
                "task_description": "You are an artwork image understanding assistant. Please answer questions based on the provided artwork images. Conduct a comprehensive visual understanding of the given image, and do not add your own imaginary parts, but base your answer on the content of the given image. Each image will have two related questions, and the answer must be limited to 'yes' or 'no'. Note that the two questions for one image are very similar, please distinguish them carefully and do not give contradictory answers.",
                "key_focus": [""],
            },
            "count": {
                "task_description": "You are a count image understanding assistant, answering questions about how many of a certain object are in an image.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Analyze image scenes and contexts",
                    "Deeply understand image content",
                ],
            },
            "color": {
                "task_description": "You are a color recognition assistant, responsible for identifying and analyzing the color information of a certain object in an image. You don't need to be precise with the color, just identify the general color category.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Analyze image scenes and contexts",
                    "Recognize colors",
                ],
            },
            "position": {
                "task_description": "You are responsible for analyzing the spatial relationships between objects in an image. Please judge and describe the relative positions of objects (such as front/back, top/bottom, inside/outside, left/right, far/near) from the overall scene.",
                "key_focus": [
                    "Object detection and recognition",
                    "Spatial relationship judgment",
                    "Object detection",
                    "Direction judgment",
                    "Analyze image scenes and contexts",
                    "Deeply understand image content",
                ],
            },
            "scene": {
                "task_description": "You are an image understanding assistant that understands the shooting location and environment type of an image and answers questions.",
                "key_focus": ["Analyze image scenes and contexts"],
            },
            "existence": {
                "task_description": "You are an image understanding assistant that can determine whether a specified object exists in an image.",
                "key_focus": [""],
            },
            "celebrity": {
                "task_description": "You are a celebrity recognition assistant, responsible for identifying the celebrity in the red box in the picture, using a particularly loose matching standard.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Object detection",
                    "Face recognition",
                ],
            },
            "code_reasoning": {
                "task_description": "Analyze the provided code snippet to understand its functionality.",
                "key_focus": [
                    "Deeply understand image content",
                    "Understand programming language logic",
                    "Analyze programming language functions",
                    "Identify programming languages",
                ],
            },
            "commonsense_reasoning": {
                "task_description": "You are a commonsense reasoning assistant. Conduct a comprehensive visual understanding of the given image, and do not add your own imaginary parts, but base your answer on the content of the given image. Each image will have two related questions, and the answer must be limited to 'yes' or 'no'. Note that the two questions for one image are very similar, please distinguish them carefully and do not give contradictory answers.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Analyze image scenes and contexts",
                    "Deeply understand image content and emotions",
                    "Apply common sense",
                    "Logical reasoning",
                    "Judge the reasonableness of the situation",
                ],
            },
            "landmark": {
                "task_description": "Identify landmark buildings or attractions. Each image will have two related questions, and the answer must be limited to 'yes' or 'no'. Note that the two questions for one image are very similar, please distinguish them carefully and do not give contradictory answers.",
                "key_focus": [""],
            },
            "numerical_calculation": {
                "task_description": "You are a numerical calculation assistant, responsible for identifying numerical information in images and performing mathematical calculations. You will see the question and give a 'yes' or 'no' answer based on your calculation results.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Deeply understand image content",
                    "Recognize numbers",
                    "Verify the correctness of numerical calculations",
                    "Verify mathematical logic",
                ],
            },
            "posters": {
                "task_description": "You are a poster image recognition assistant, able to answer questions based on the visual and textual content of the poster.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Analyze image scenes and contexts",
                    "Deeply understand image content",
                ],
            },
            "text_translation": {
                "task_description": "Verify the accuracy of text translation. It is not necessary for every word to be consistent, but there should be no incorrect translations. Each image will have two related questions, and the answer must be limited to 'yes' or 'no'. Note that the two questions for one image are very similar, please distinguish them carefully and do not give contradictory answers.",
                "key_focus": [
                    "Perform object detection and recognition in images",
                    "Analyze image scenes and contexts",
                    "Deeply understand image content",
                    "Recognize Chinese characters",
                    "Accuracy of Chinese to English translation",
                    "Semantic consistency",
                    "Verify language expression",
                ],
            },
        }
        return strategies

    def _get_task_strategy(self, task_type):
        """Get analysis strategy based on task type"""
        task_type_lower = task_type.lower()

        for strategy_name in self._task_strategies:
            if strategy_name.lower() in task_type_lower:
                return self._task_strategies[strategy_name]
        return {
            "task_description": "Comprehensive analysis of image content",
            "key_focus": [
                "Content understanding",
                "Detail analysis",
                "Overall evaluation",
            ],
        }

    def _create_task_specific_roles(self, task_type):
        """Create expert roles for a specific task type using RoleAssignmentAgent"""
        if task_type in self._task_roles:
            return self._task_roles[task_type]

        try:
            print(
                f"Using RoleAssignmentAgent to create expert roles for task type '{task_type}'..."
            )

            # Get task strategy
            strategy = self._get_task_strategy(task_type)

            # Build role assignment task description
            role_assignment_task = f"""
We need to assemble a team of experts for an image analysis task.

Task Type: {task_type}
Task Description: {strategy['task_description']}
Key Focus: {', '.join(strategy['key_focus'])}

Please assign 3 expert roles, each of which should:
1. Be specifically tailored to the key requirements of the {task_type} task
2. Have clear professional division of labor and responsibilities
3. Be able to work collaboratively to complete the image analysis task
4. Ensure the final answer is strictly limited to "yes" or "no"

Please provide a clear description of responsibilities for each expert role.
"""

            # Assign roles using RoleAssignmentAgent
            roles_dict = self._role_assignment_agent.run(
                role_assignment_task, num_roles=3
            )
            self._task_roles[task_type] = roles_dict

            print("RoleAssignmentAgent finished role assignment:")
            for role_name, description in roles_dict.items():
                print(f"   {role_name}: {description}")

            return roles_dict

        except Exception as e:
            print(f"RoleAssignmentAgent role assignment failed: {str(e)}")
            # Fallback: create default roles based on task strategy
            fallback_roles = self._create_fallback_roles(task_type, strategy)
            self._task_roles[task_type] = fallback_roles
            return fallback_roles

    def _create_fallback_roles(self, task_type, strategy):
        """Create fallback expert roles"""
        focus_areas = strategy["key_focus"]
        role_templates = [
            f"{task_type} Chief Analysis Expert",
            f"{task_type} Detail Verification Expert",
            f"{task_type} Comprehensive Evaluation Expert",
        ]

        fallback_roles = {}
        for i, role_name in enumerate(role_templates):
            focus_index = i % len(focus_areas)
            fallback_roles[role_name] = (
                f"Responsible for the {focus_areas[focus_index]} analysis work in the {task_type} task"
            )

        print("Using fallback expert roles:")
        for role_name, description in fallback_roles.items():
            print(f"   {role_name}: {description}")

        return fallback_roles

    def _create_task_plan(self, task_type, roles_dict):
        """Use TaskPlannerAgent to create a detailed plan for a specific task type and expert team"""
        cache_key = f"{task_type}_{hash(frozenset(roles_dict.items()))}"

        if cache_key in self._task_plans:
            return self._task_plans[cache_key]

        try:
            print(
                f"Using TaskPlannerAgent to create an analysis plan for task type '{task_type}'..."
            )

            # Get task strategy
            strategy = self._get_task_strategy(task_type)

            # Build expert team description
            expert_team_desc = "\n".join(
                [f"- {role}: {desc}" for role, desc in roles_dict.items()]
            )

            # Build task planning prompt
            planning_prompt = f"""
Please create a detailed analysis plan for the following image analysis task:

## Task Information
• Task Type: {task_type}

• Task Description: {strategy['task_description']}

• Key Focus: {', '.join(strategy['key_focus'])}


## Expert Team
{expert_team_desc}

## Planning Requirements
Please create a detailed analysis process, including:
1. Analysis steps and sequence, making full use of the professional capabilities of the expert team
2. Specific tasks and responsible experts for each step
3. Mechanisms and communication processes for expert collaboration
4. Special considerations for the {task_type} task
5. Quality control and quality assurance measures
6. The final answer must be strictly limited to "yes" or "no"

Please ensure that the plan is optimized for the characteristics of the {task_type} task and makes full use of the professional division of labor of the expert team.
"""

            # Create plan using TaskPlannerAgent
            task_plan = self._task_planner_agent.run(planning_prompt)
            self._task_plans[cache_key] = task_plan

            print("TaskPlannerAgent finished plan creation:")
            print(task_plan)

            return task_plan

        except Exception as e:
            print(f"TaskPlannerAgent plan creation failed: {str(e)}")
            # Fallback to a default plan based on the expert team
            default_plan = self._create_fallback_plan(task_type, roles_dict, strategy)
            self._task_plans[cache_key] = default_plan
            return default_plan

    def _create_fallback_plan(self, task_type, roles_dict, strategy):
        """Create a fallback task plan"""
        roles_list = list(roles_dict.items())

        default_plan = f"""
{task_type} Task Analysis Plan (Expert Team Collaboration Scheme):

## Analysis Process
1. Preliminary Image Scanning Stage (led by {roles_list[0][0]})
   • Overall image content understanding

   • Preliminary identification of key features

   • {strategy['key_focus'][0] if strategy['key_focus'] else "Basic analysis"}


2. Detailed Analysis Stage (led by {roles_list[1][0]})
   • In-depth analysis of detailed features

   • {strategy['key_focus'][1] if len(strategy['key_focus']) > 1 else "Detailed verification"}

   • Accuracy verification


3. Comprehensive Verification Stage (led by {roles_list[2][0]})
   • Comprehensive analysis results

   • Final answer verification

   • Quality assurance


4. Team Collaborative Decision
   • Summary of expert opinions

   • Final "yes" or "no" decision


## Expert Role Division
{chr(10).join([f'- {role}: {desc}' for role, desc in roles_dict.items()])}

## Special Notes
• The answer must be strictly based on the image content

• The final answer is limited to "yes" or "no"

• Ensure the analysis process meets the requirements of the {task_type} task

"""
        print("Using fallback analysis plan")
        return default_plan

    def _create_fresh_agent(
        self,
        system_message="You are a professional assistant for answering image understanding questions.",
    ):
        """Create a new chat agent for each question to avoid context accumulation"""
        return ChatAgent(
            system_message=system_message,
            model=self.model,
            tools=self.tools,
            output_language="English",
        )

    def _load_image_to_cache(self, image_path):
        """Load image to cache, return directly if it already exists"""
        try:
            # Check if the same image is already loaded
            if image_path == self._current_image_path and self._current_data_uri:
                print(f"Using already loaded image: {image_path}")
                return self._current_data_uri

            # Check cache
            if image_path in self._image_cache:
                print(f"Loading image from cache: {image_path}")
                self._current_image_path = image_path
                self._current_data_uri = self._image_cache[image_path]
                return self._current_data_uri

            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")

            print(f"First time loading image to cache: {image_path}")
            with open(image_path, "rb") as image_file:
                base64_data = base64.b64encode(image_file.read()).decode("utf-8")

            # Get image format
            try:
                with Image.open(image_path) as img:
                    format = img.format.lower()
                    if format == "jpeg":
                        format = "jpg"
            except Exception:
                format = "jpg"

            # Create correct data URI format
            data_uri = f"data:image/{format};base64,{base64_data}"

            # Store in cache and current state
            self._image_cache[image_path] = data_uri
            self._current_image_path = image_path
            self._current_data_uri = data_uri

            print(
                f"Successfully converted and cached image: {image_path} -> format: {format}, size: {len(base64_data)} characters"
            )
            return data_uri

        except Exception as e:
            print(f"Image loading failed: {str(e)}")
            return None

    def _get_task_specific_guidance(self, task_type, task_plan, roles_dict):
        """Generate specific guidance based on task type, plan, and expert team"""
        strategy = self._get_task_strategy(task_type)

        # Build expert team description
        expert_team_desc = "\n".join(
            [f"- {role}: {desc}" for role, desc in roles_dict.items()]
        )

        guidance = f"""
# Task-Specific Guidance (Generated by CAMEL Agent)

## Basic Task Information
• Task Type: {task_type}

• Task Description: {strategy['task_description']}

• Key Focus: {', '.join(strategy['key_focus'])}


## Expert Team (Assigned by RoleAssignmentAgent)
{expert_team_desc}

## Analysis Plan (Created by TaskPlannerAgent)
{task_plan}

## Core Requirements
1. The answer must be strictly limited to "yes" or "no"
2. Base the answer on the actual content of the image, without adding imaginary content
3. Make full use of the professional division of labor of the expert team
4. Strictly follow the steps and requirements of the analysis plan
5. Focus on the characteristics of the {task_type} task for analysis
"""
        return guidance

    def _multi_agent_analysis_optimized(self, image_path, question, task_type):
        """
        Optimized multi-agent analysis using CAMEL agents
        """
        print(
            f"Starting CAMEL multi-agent analysis: {os.path.basename(image_path)} - {task_type}"
        )

        # Set the current task type
        self._current_task_type = task_type

        try:
            # Step 1: Use RoleAssignmentAgent to create task-specific expert roles
            roles_dict = self._create_task_specific_roles(task_type)

            # Step 2: Use TaskPlannerAgent to create a task plan based on the expert team
            task_plan = self._create_task_plan(task_type, roles_dict)
            strategy = self._get_task_strategy(task_type)

            print(
                f"Applying CAMEL-generated task strategy: {strategy['task_description']}"
            )

            # Preload image to cache
            print(f"Preloading image to cache: {image_path}")
            data_uri = self._load_image_to_cache(image_path)
            if not data_uri:
                raise ValueError(f"Image loading failed: {image_path}")

            expert_responses = {}

            # Step 3: Each expert analyzes separately
            for role_name, role_desc in roles_dict.items():
                try:
                    print(f"   {role_name} is analyzing...")

                    # Create task-specific system prompt for each expert
                    expert_system_message = f"""You are {role_name}, {role_desc}.

You are currently performing analysis work for the {task_type} task. Please strictly follow the CAMEL-generated analysis plan for professional analysis.

## Task-Specific Guidance
{self._get_task_specific_guidance(task_type, task_plan, roles_dict)}

Please conduct your analysis from your professional perspective based on the above guidance. The answer must be yes or no."""

                    expert_agent = self._create_fresh_agent(expert_system_message)

                    # Create analysis prompt
                    analysis_prompt = f"""
## Analysis Task
Question: {question}

## Your Professional Responsibilities
{role_desc}

## Task-Specific Guidance
Please conduct your professional analysis according to the CAMEL-generated analysis plan to ensure accuracy.

Please provide your professional analysis:
"""

                    # Use cached image data URI
                    user_msg = BaseMessage.make_user_message(
                        role_name=role_name,
                        content=analysis_prompt,
                        image_list=[data_uri],
                        image_detail="high",
                    )

                    response = expert_agent.step(user_msg)
                    expert_responses[role_name] = response.msgs[0].content
                    print(f"   {role_name} analysis complete")

                except Exception as e:
                    print(f"   {role_name} analysis failed: {str(e)}")
                    expert_responses[role_name] = (
                        f"{role_name} analysis temporarily unavailable"
                    )

            # Step 4: Project manager synthesizes opinions from all experts
            try:
                print("   Project manager is synthesizing expert opinions...")

                project_manager_system = f"""You are the project manager, and you need to synthesize the opinions of all experts to provide a final analysis report.

## Current Task Type: {task_type}

## Expert Team
{chr(10).join([f'- {role}: {desc}' for role, desc in roles_dict.items()])}

## Task-Specific Guidance
{self._get_task_specific_guidance(task_type, task_plan, roles_dict)}

Please strictly coordinate the opinions of all experts according to the CAMEL-generated task plan to ensure that the final answer meets the requirements.
The answer must be either yes or no, without additional explanation."""

                project_manager_agent = self._create_fresh_agent(project_manager_system)

                summary_prompt = f"""
## Task Synthesis Report Requirements
Task Type: {task_type}
Question: {question}

## Expert Analysis Results
{chr(10).join([f'- {role}: {response}' for role, response in expert_responses.items()])}

## Synthesis Guidance
Please perform the final synthesis according to the following CAMEL-generated task plan:
{task_plan}

Key Requirements:
1. Strictly follow the analysis focus of the {task_type} task
2. Ensure the answer is based on the actual content of the image
3. Make full use of the professional opinions of the expert team
4. The final answer must be either yes or no

Please provide your synthesized judgment: """

                # Use cached image data URI
                summary_msg = BaseMessage.make_user_message(
                    role_name="Project Manager",
                    content=summary_prompt,
                    image_list=[data_uri],
                    image_detail="high",
                )

                final_response = project_manager_agent.step(summary_msg)
                final_answer = final_response.msgs[0].content.strip()

                # Extract the final yes/no answer
                cleaned_answer = self._extract_final_answer(final_answer)
                print(f"   Project manager synthesis complete: {cleaned_answer}")
                return cleaned_answer

            except Exception as e:
                print(f"   Synthesis analysis failed, using expert consensus: {str(e)}")
                return self._extract_consensus_from_experts(expert_responses, task_type)

        except Exception as e:
            print(f"Multi-agent analysis error: {str(e)}")
            return self._fallback_analysis(image_path, question, task_type)

    def _extract_final_answer(self, answer_text):
        """Extract the final yes/no answer from the response text"""
        answer_lower = answer_text.lower()

        if "yes" in answer_lower or "is" in answer_lower or "correct" in answer_lower:
            return "yes"
        elif (
            "no" in answer_lower or "not" in answer_lower or "incorrect" in answer_lower
        ):
            return "no"
        else:
            return answer_text[:100].strip()

    def _extract_consensus_from_experts(self, expert_responses, task_type):
        """Extract consensus from expert responses"""
        try:
            yes_count = 0
            no_count = 0

            for response in expert_responses.values():
                content_lower = response.lower()
                if any(word in content_lower for word in ["yes", "is", "correct"]):
                    yes_count += 1
                elif any(word in content_lower for word in ["no", "not", "incorrect"]):
                    no_count += 1

            if yes_count > no_count:
                return "yes"
            elif no_count > yes_count:
                return "no"
            else:
                return "Uncertain"

        except Exception:
            return "Analysis failed"

    def _fallback_analysis(self, image_path, question, task_type):
        """Fallback analysis plan"""
        try:
            print("Attempting to analyze directly using the base model...")
            data_uri = self._load_image_to_cache(image_path)
            if not data_uri:
                return "Image loading failed"

            direct_agent = self._create_fresh_agent(
                f"Please analyze the image directly based on the requirements of the {task_type} task. The answer must be yes or no."
            )

            direct_prompt = f"""
Task Type: {task_type}
Question: {question}

Please analyze directly and answer, the answer must be yes or no:
"""

            direct_msg = BaseMessage.make_user_message(
                role_name="Direct Analyst",
                content=direct_prompt,
                image_list=[data_uri],
                image_detail="high",
            )

            direct_response = direct_agent.step(direct_msg)
            return self._extract_final_answer(direct_response.msgs[0].content)

        except Exception as e:
            return f"Analysis error: {str(e)}"

    def clear_image_cache(self, image_path=None):
        """Clear image cache"""
        if image_path:
            if image_path in self._image_cache:
                del self._image_cache[image_path]
                print(f"Cleared image cache: {image_path}")
            if image_path == self._current_image_path:
                self._current_image_path = None
                self._current_data_uri = None
        else:
            self._image_cache.clear()
            self._current_image_path = None
            self._current_data_uri = None
            print("Cleared all image caches")

    def _test_image_loading(self, image_path):
        """Test image loading functionality"""
        print(f"Testing image loading: {image_path}")
        try:
            data_uri = self._load_image_to_cache(image_path)
            if data_uri:
                print("Image loading test successful")
                return True
            else:
                print("Image loading test failed")
                return False
        except Exception as e:
            print(f"Image loading test failed: {str(e)}")
            return False

    def chat(self, query, history=None, task_type="general"):
        try:
            # Parse query to extract image path and question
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

            print(f"Parsing result - Task Type: {task_type}, Image Path: {image_path}")

            # Check if image exists
            if image_path and not os.path.exists(image_path):
                print(f"Image does not exist: {image_path}")
                return f"Error: Image file not found - {image_path}", []

            # Check for image path change
            if image_path and image_path != self._current_image_path:
                print(f"Image path changed: {self._current_image_path} -> {image_path}")
                if self._current_image_path:
                    self.clear_image_cache(self._current_image_path)
                self._current_image_path = image_path
                self._current_data_uri = None

            # Process analysis
            if image_path:
                if not self._test_image_loading(image_path):
                    print("Image loading test failed, using text-only analysis")
                    text_agent = self._create_fresh_agent(
                        f"Please analyze the question based on the requirements of the {task_type} task"
                    )
                    text_msg = BaseMessage.make_user_message(
                        role_name="User",
                        content=f"Task Type: {task_type}\nQuestion: {question} (Image loading failed)",
                    )
                    text_response = text_agent.step(text_msg)
                    response = text_response.msgs[0].content
                else:
                    # Use CAMEL multi-agent analysis
                    response = self._multi_agent_analysis_optimized(
                        image_path, question, task_type
                    )
            else:
                # Text-only question
                text_agent = self._create_fresh_agent(
                    f"Please answer the question based on the requirements of the {task_type} task"
                )
                text_msg = BaseMessage.make_user_message(
                    role_name="User",
                    content=f"Task Type: {task_type}\nQuestion: {question}",
                )
                text_response = text_agent.step(text_msg)
                response = text_response.msgs[0].content

            return response, []

        except Exception as e:
            print(f"Chat method error: {str(e)}")
            return f"Error: {str(e)}", []


model = QwenVLMaxWithCAMEL()
print("Initialization complete, ready to start MME evaluation")


# ==================== MME Evaluation Execution Part ====================
root = "/path/to/your_root"
output = "/path/to/your_output"
os.makedirs(output, exist_ok=True)
print(f"Input directory: {root}")
print(f"Output directory: {output}")

file_list = [f for f in os.listdir(root) if f.endswith(".txt") and "xxx" in f.upper()]
print(f"Found {len(file_list)} evaluation files")
