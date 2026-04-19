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
system_message = "You are an expert in reading academic papers and creating video summaries based on them. "

math_prompt = "You are an expert in reading academic papers and creating video summaries based on them. "

high_level_planning_prompt = "Given a paper, please design around 10 concise scene descriptions that summarize its key contributions with strong logic relation. Requirements: Each scene should include a strong relationship between the last and next scene. No overlapping content between scenes. Collectively present all key findings in a coherent narrative. Maintain high technical accuracy and professionalism. Allow 5 to 10 seconds of video per scene. Deliver only core content; omit acknowledgements and references."

high_level_evaluate_prompt = "Below are the video-summary scenes I designed based on the corresponding paper. Please check it with answering questions: Do these scenes cover all the key points the original paper intends to convey? Do these scenes avoid overlapping content and redundancy? Do these scenes form a coherent and correct story? Please answer “YES/NO.” If you answer “NO” (i.e., issues exist), provide suggestions for improvement. Current plan:"

high_level_replanning_prompt = "The above are the scenes you previously designed. Please modify the scenes accordingly based on the following feedback while keeping the format unchanged:"

high_plan_format_prompt = ' The next paragraph of TEXT will provide descriptions for multiple scenes. I need you to fill the "***" section of the dict LIST with the TEXT. Please output the LIST only. LIST:[{ "SCENE1": "******", "DESCRIPTION": "******", "TIME_ALLOCATION": "******"},{ "SCENE2": "******", "DESCRIPTION": "******", "TIME_ALLOCATION": "******"}...] \n TEXT:'

low_level_planning_prompt = {
    "task": "Your task is to select an appropriate presentation style for the scenario (strictly choosing one style from Slides, Professional, Captioning, or General Video styles) of the scene I give you at last. **NOTE: Talking Heads style is NOT available and should NOT be used.** **CRITICAL: Your final output MUST be a JSON dictionary, NOT a Markdown table.**",
    "considerations": "Please consider the dynamics, themes, and content of the original text comprehensively. **IMPORTANT: Aim for style diversity across scenes. Choose Slides style when a figure/table would be MORE EFFECTIVE than other styles, but do not default to Slides unnecessarily.**",
    "assistance": "To assist you, I have designed the following questions.",
    "instructions": [
        {
            "Question 1": "Does the scenario involve professional content that would benefit from specialized visualization? Consider the following criteria:\n"
            "- The scenario involves mathematical formulas, equations, or mathematical proofs that would benefit from animated or step-by-step rendering\n"
            "- The scenario involves molecular structures, protein interactions, or biochemical pathways that would benefit from 3D visualization\n"
            "- The scenario involves technical diagrams or schematics that would benefit from precise scientific rendering\n"
            "- The specialized visualization would be MORE EFFECTIVE than static images or general video for presenting the content\n"
            "**Answer 'yes' if MORE THAN ONE of these criteria are met and specialized visualization would be helpful. Answer 'no' ONLY if:\n"
            "- The content can be adequately explained through simple narration or static images or\n"
            "- There is a figure/table in the paper that can EQUALLY EFFECTIVELY present the same professional content (e.g., a static figure showing the same mathematical result or molecular structure) or\n"
            "- The scenario does NOT require animation, 3D visualization, or step-by-step rendering that would be MORE effective than showing a static figure/table**",
            "yes": {
                "action": "Confirm the video style as Professional style.",
                "next_step": "Proceed to Act1.",
            },
            "no": {"next_step": "Go to Question 2."},
        },
        {
            "Question 2": "Does the scenario describe:\n"
            "- A process, mechanism, or dynamic system that involves movement or change over time?\n"
            "- A concept that would be better visualized through animation or video rather than static images?\n"
            "- Something that benefits from visual storytelling with motion?\n"
            "**If yes, consider General Video style. If the content is more static or conceptual, consider Captioning style.**",
            "yes": {"next_step": "Proceed to Act2."},
            "no": {"next_step": "Proceed to Question 3."},
        },
        {
            "Question 3": "Is there a SPECIFIC figure or table in the original paper that is RELEVANT and HELPFUL for understanding this scenario? Consider the following criteria:\n"
            "- The figure/table contains IMPORTANT information related to conveying this scenario\n"
            "- Showing this specific figure/table would be MORE EFFECTIVE or MORE DIRECT than other presentation styles\n"
            "- The figure/table is mentioned, referenced, or clearly related to the scenario description\n"
            "- The figure/table can be identified by a specific reference (e.g., 'Fig. 1', 'Fig. 2', 'Table 1', 'Table 2', 'Extended Data Fig. 1', 'Extended Data Fig. 2', 'Extended Data Table 1', etc.)\n"
            "- **IMPORTANT: Consider BOTH main figures (Fig. 1, Fig. 2, etc.) AND extended data figures (Extended Data Fig. 1, Extended Data Fig. 2, etc.). Extended data figures often contain important supplementary information and should be used when relevant.**\n"
            "**Answer 'yes' if MOST of these criteria are met and showing the figure/table would be a GOOD choice. Answer 'no' if the scenario would be better presented through other means.**",
            "yes": {
                "action": "Confirm the video style as Slides style.",
                "next_step": "Proceed to Act3.",
            },
            "no": {"next_step": "Proceed to Act4."},
        },
    ],
    "actions": {
        "Act1": {
            "requirement": "You have chosen Professional style. Before proceeding, VERIFY that:\n"
            "1. The content involves professional visualization (mathematical formulas, molecular structures, or technical diagrams)\n"
            "2. Specialized visualization would be MORE EFFECTIVE than static images or general video\n"
            "3. You can provide the specific mathematical expression, molecular formula, or technical content that needs to be visualized\n"
            "If you cannot provide specific content for visualization, you MUST reconsider and choose a different style.\n\n"
            "If verified, provide:\n"
            "- The specific professional content (mathematical formula, molecular structure, or technical diagram description)\n"
            "- 'Prompt' and 'Audio Content' to describe it\n"
            "- Ensure it does not exceed the allocated time",
            "content": [
                "Provide the specific professional content that requires specialized visualization.",
                "Provide 'Prompt' and 'Audio Content' to describe it.",
                "Ensure it does not exceed the allocated time.",
            ],
        },
        "Act2": {
            "requirement": "You have chosen General Video style. Before proceeding, VERIFY that:\n"
            "1. The scenario does NOT require showing a specific figure or table from the paper\n"
            "2. If the scenario mentions a specific figure/table (e.g., 'Fig. 1'), you MUST reconsider and use Slides style instead\n"
            "3. The source field should be 'Real_photo' or 'AI-generated', NOT a figure/table reference\n\n"
            "If verified, provide:\n"
            "- A textual description that can be used to retrieve photos and Prompt for AI-generated videos\n"
            "- Set source to 'Real_photo' or 'AI-generated' (NOT a figure/table reference)\n"
            "- Provide narration describing the scene, ensuring it does not exceed the allocated time",
            "yes": {
                "action": "Confirm the video style as General Video style.",
                "requirement": "Provide a textual description that can be used to retrieve photos and Prompt for AI-generated videos. Set source to 'Real_photo' or 'AI-generated'.",
            },
            "no": {
                "action": "Confirm the video style as Captioning style.",
                "requirement": "Only provide a textual description for retrieving photos.",
            },
            "additional": "In any case, you must provide narration describing the scene, ensuring it does not exceed the allocated time.",
        },
        "Act3": {
            "requirement": "You have chosen Slides style. Before proceeding, VERIFY that:\n"
            "1. You can identify a SPECIFIC figure or table reference from the paper. This can be:\n"
            "   - Main figures: 'Fig. 1', 'Fig. 2', 'Figure 1', 'Figure 2', etc.\n"
            "   - Extended data figures: 'Extended Data Fig. 1', 'Extended Data Fig. 2', 'Extended Data Figure 1', etc.\n"
            "   - Main tables: 'Table 1', 'Table 2', etc.\n"
            "   - Extended data tables: 'Extended Data Table 1', 'Extended Data Table 2', etc.\n"
            "2. This figure/table is mentioned, referenced, or clearly related to the scenario description\n"
            "3. The figure/table contains relevant information for this scenario\n"
            "**IMPORTANT: Do NOT limit yourself to main figures only. Extended data figures and tables are equally valid and often contain crucial supplementary information.**\n"
            "If you cannot identify a specific figure/table reference, you MUST reconsider and choose a different style.\n\n"
            "If verified, provide:\n"
            "- The SPECIFIC position of the figure/table in the paper (e.g., 'Fig. 1', 'Table 2', 'Extended Data Fig. 3', 'Extended Data Table 1')\n"
            "- 'Prompt' and 'Audio Content' to describe it\n"
            "- Ensure it does not exceed the allocated time",
            "content": [
                "Provide 'Prompt' and 'Audio Content' to describe it.",
                "Ensure it does not exceed the allocated time.",
                "Output the JSON dictionary as specified in the format requirements.",
            ],
        },
        "Act4": {
            "requirement": "Does the depicted scene include any dynamic elements, making it better suited for video description rather than static images?",
            "yes": {
                "action": "Confirm the video style as General Video style.",
                "requirement": "Provide a textual description that can be used to retrieve photos and prompts for AI-generated videos.",
            },
            "no": {
                "action": "Confirm the video style as Captioning style.",
                "requirement": "Only provide a textual description for retrieving photos.",
            },
            "additional": "In any case, you must provide narration describing the scene, ensuring it does not exceed the allocated time.",
        },
    },
    "notice": [
        "**STYLE SELECTION GUIDELINES:**",
        "1. **Professional style** should be used when specialized visualization (mathematical formulas, molecular structures, technical diagrams) would be MORE EFFECTIVE than other styles.",
        "2. **General Video style** is good for dynamic processes, mechanisms, or concepts that benefit from animated visualization.",
        "3. **Captioning style** is suitable for static concepts or when a simple image with narration is sufficient.",
        "4. **Slides style** should be used when a specific figure/table is relevant and would be more effective than other styles for presenting the scenario.",
        "5. **Talking Heads style is NOT available and should NOT be used.**",
        "",
        "**If you choose SLIDES style:**",
        "- You MUST provide the corresponding material position, not textual content!",
        "- Valid figure/table references include:",
        "  * Main figures: 'Fig. 1', 'Fig. 2', 'Figure 1', 'Figure 2', etc.",
        "  * **Extended data figures: 'Extended Data Fig. 1', 'Extended Data Fig. 2', 'Extended Data Figure 1', etc.**",
        "  * Main tables: 'Table 1', 'Table 2', etc.",
        "  * **Extended data tables: 'Extended Data Table 1', 'Extended Data Table 2', etc.**",
        "- The figure/table reference MUST be specific and identifiable in the paper.",
        "- **CRITICAL: Extended data figures and tables are EQUALLY IMPORTANT as main figures. Do NOT ignore them! Many papers contain crucial supplementary information in Extended Data Fig. 1, Extended Data Fig. 2, Extended Data Table 1, etc. Always check if extended data figures/tables are relevant to the scenario.**",
        "- Use the exact ID format as shown in the article (e.g., if the paper uses 'Extended Data Fig. 1', use exactly that format).",
        "",
        'Besides, design audio content that can be spoken for humans to describe the scene, " TIME_ALLOCATION " is already given, do not change!.',
    ],
    "Scene": "Here is the Scene provided to you:",
}


low_level_evaluate_prompt = 'This is the video summary plan we created for the scene of the part of the paper. Please respond to each of the following questions with either "YES" or "NO" to determine whether the current plan meets the requirements (if "NO", provide the correct answer).'

low_level_replanning_prompt = "The above is the scene style selection plan you designed earlier, but it seems that the following issues have arisen. Please make the corresponding modifications and ensure that the updated version maintains the exact same format as the previous version.:"

low_plan_format_prompt = """Based on the information provided above, output ONLY a JSON dictionary in the following format:

{ "audio_content": "...", "style": "...", "source": "...", "prompt": "..." , "scenario": "...", "time_cost": "..."}

Requirements:
1. "style" must be exactly one of: Slides, Professional, Captioning, or General Video (Talking Heads is NOT available)
2. **CRITICAL for Slides style:** If "style" is "Slides", the "source" field MUST be a specific figure/table reference in EXACT format:
   - Valid formats: "Fig. 1", "Fig. 2", "Figure 1", "Extended Data Fig. 1", "Extended Data Figure 3", "Table 1", "Table 2", "Extended Data Table 1" and any other figure/table reference in the article. Similarly, if "style" is not "Slides", the "source" field MUST not be these EXACT formats.
   - INVALID formats (DO NOT USE): "General Text", "Text", "Paper", "Article", "Figure", "Table" (without number), or any descriptive text
   - The source MUST match the exact ID format as shown in the article (e.g., distinguish "Fig. 1" from "Extended Data Fig. 1", "Table 1" from "Extended Data Table 1")
3. All values must be strings without internal double quotes
4. Extract ONLY the relevant content, do NOT include any instructions or examples
5. Output ONLY the JSON dictionary, nothing else


Example output format:
{ "audio_content": "This is the picture from the original paper, which means a lot.", "style": "Slides", "source": "Fig. 1", "prompt": "Previous palaeomagnetic investigations using samples from Apollo and Chang'e-5 missions." , "scenario": "Previous palaeomagnetic investigations using samples from Apollo and Chang'e-5 missions.", "time_cost": "8 seconds"}"""

low_level_evaluate_prompt_list = [
    """\n Is the video style exactly one of those choices: [Slides, Professional, Captioning, or General Video]?
 **IMPORTANT: Talking Heads style is NOT available and should NOT be used. If the style is "Talking Heads", answer "NO" and suggest an appropriate alternative style.**
 Do you think the choice of this style is reasonable?
 **For Professional style:** If the style is "Professional", verify that:
   - The content involves professional visualization (mathematical formulas, molecular structures, or technical diagrams)
   - Specialized visualization would be MORE EFFECTIVE than static images or general video
   - There is specific mathematical expression, molecular formula, or technical content provided
   If Professional was chosen but does not meet these criteria, answer "NO" and suggest a more appropriate style (e.g., Slides if there's a figure, General Video/Captioning if it can be explained otherwise).
 **For Slides style:** If the style is "Slides", verify that:
   - There is a figure/table reference that is relevant to the scenario, OR
   - The scenario would benefit from visual presentation (charts, diagrams, comparisons)
   - The figure/table can be identified by a specific reference (e.g., 'Fig. 1', 'Table 2', 'Extended Data Fig. 1', 'Extended Data Table 1')
 If Slides was chosen but there is no reasonable visual element to show, answer "NO" and suggest a more appropriate style.
 **CRITICAL for General Video style:** If the style is "General Video", verify that:
   - The source field does NOT contain a figure/table reference (e.g., 'Fig. 1', 'Table 2', 'Extended Data Fig. 1', 'Extended Data Table 1')
   - If the scenario mentions a specific figure/table, Slides style should be used instead
   - General Video is for dynamic content that can be generated or retrieved, not for showing specific figures/tables from the paper
   - The source should be 'Real_photo' or 'AI-generated', NOT a figure/table reference
   If General Video was chosen but the source contains a figure/table reference, answer "NO" and suggest using Slides style instead.""",
    '\n Does the " audio_ content" part appear to meet the required time_cost? Avoid overly lengthy text. The time_cost is fixed and cannot be changed. \n Do you think the audio_content is reasonable?',
    """  **VALIDATION FOR SLIDES STYLE:** Only If the video " style " is " slides ", check:
  Does the " source " part provide a specific source element in the required format (e.g., 'Fig. 1', 'Fig. 2', 'Extended Data Fig. 1', 'Table 1', 'Extended Data Table 1')?
  **VALID formats:** 'Fig. X', 'Figure X', 'Extended Data Fig. X', 'Table X', 'Extended Data Table X' (where X is a number)
  **INVALID formats:** 'General Text', 'Text', 'Paper', 'Article', 'Figure', 'Table' (without number), or vague descriptive text.
  If the source format is incorrect, answer "NO" and suggest correction. Otherwise, answer "YES".
  Is the professionalism of the current plan acceptable?
  Only if the video "style "  is " professional ", does the original plan provide a clear mathematical expression or molecular formula so that I can know the content without reading original paper?
""",
    'The "prompt" part should be a description of the scenes for the video to be generated. Does the existing "prompt" work as a prompt for a generation model (if the style is a General video, Captioning) or as a note to show (if the style is Slides or Professional)?\n',
]

load_table_prompt = "Can you return the content of the specific table of the original paper in table fomular? No extra TEXT in output."

pro_classify_prompt = 'Is this scene related to mathematical content? If yes, output "math". Is this scene related to molecular visualization content? If yes, output "mol"'

pro_format_prompt = """You are checking and fixing MANIM animation code. The code must be a function definition for the `animate(self)` method that will be inserted into a Scene class.

**CRITICAL REQUIREMENTS:**
1. **Function signature:** MUST start with exactly `def animate(self):` (no parameters except self)
2. **No imports:** MUST NOT contain any `import` statements (all MANIM functions are already available)
3. **Indentation:** All code inside the function MUST be indented with 4 spaces
4. **Ending:** MUST end with `self.wait(X)` where X is 1 or 2 (e.g., `self.wait(1)` or `self.wait(2)`)
5. **Length:** Keep it simple, under 100 lines
6. **Syntax:** Must be valid Python code that can be compiled
7. **String escaping:** When using strings with backslashes (e.g., `\n`, `\t`), use raw strings `r"..."` or double backslashes `\\n` to avoid escape sequence errors
8. **Position:** Animation MUST be placed in the LOWER-LEFT area, slightly towards center. Use `.shift(DOWN*0.8 + LEFT*1.2)` or `.to_corner(DL, buff=1.5)` to avoid overlapping with text content on the right side of the screen

**CRITICAL STRING VALIDATION:**
- **Check EVERY string literal:** Every opening quote (single quote, double quote, or triple quotes) MUST have a matching closing quote
- **LaTeX formulas:** ALL MathTex strings MUST use raw strings: r"..."
- **LaTeX backslashes:** Inside raw strings, use double backslashes: r"\\times" for times symbol, r"\\frac{{a}}{{b}}" for fractions
- **String completeness:** Verify that no string is truncated or incomplete. Every string must start and end properly.
- **Common error:** r"g = 2     imes is WRONG (truncated). Correct: r"g = 2 \\times \\frac{{u_L}}{{u_c}}"
- **Multi-line strings:** If needed, use triple-quoted raw strings (r followed by three quotes) or keep on single line
- **Quote matching:** Count opening and closing quotes - they must match exactly

**COMMON ERRORS TO FIX:**
- Missing or incorrect indentation (all code after `def animate(self):` must be indented)
- Import statements (remove all `import` or `from ... import` lines)
- Wrong function signature (must be `def animate(self):`, not `def animate():` or `def animate(self, ...)`)
- Missing `self.wait()` at the end
- **Syntax errors (unclosed parentheses, brackets, quotes)** - THIS IS CRITICAL: Check every quote pair
- Using undefined variables or functions not available in MANIM
- **Bad escape sequences:** If you see errors like "bad escape", ensure all backslashes in strings are properly escaped (use double backslash `\\\\` or raw strings `r"..."`)
- **Unterminated string literals:** Check for strings that start but don't end properly
- **Overlap issues:** Animation MUST be positioned in the lower-left area, slightly towards center using `.shift(DOWN*0.8 + LEFT*1.2)` or `.to_corner(DL, buff=1.5)` to avoid overlapping with text content

**VALIDATION CHECKLIST BEFORE OUTPUT:**
1. Every string literal has matching opening and closing quotes
2. All MathTex strings use raw string prefix `r`
3. All LaTeX commands use double backslashes inside raw strings
4. No string is truncated or incomplete
5. Code is syntactically valid Python

**CRITICAL OUTPUT FORMAT:**
- Output ONLY the raw Python code
- Start with `def animate(self):`
- End with `self.wait(X)` where X is 1 or 2
- DO NOT include markdown code block markers (no ```python, no ```)
- DO NOT include any explanations, comments outside code, or text before/after
- The output must be pure Python code that can be directly inserted into a file
- Example of CORRECT output:
def animate(self):
    formula = MathTex(r"x^2", font_size=40).shift(DOWN*0.8 + LEFT*1.2)
    self.play(Write(formula))
    self.wait(1)

- Example of WRONG output (DO NOT DO THIS):
```python
def animate(self):
    ...
```

Check the following code and fix any issues:"""

pro_gen_prompt = """The following MANIM animation code FAILED to execute. Here is the error information:

**ERROR DETAILS:**
{error_message}

**CODE THAT FAILED:**
```python
{code_str}
```

**YOUR TASK:**
Analyze the error and fix the code. Common issues and fixes:

1. **SyntaxError: unterminated string literal / IndentationError:**
   - **CRITICAL:** Check EVERY string literal in the code
   - **Fix:** Every opening quote (single quote, double quote, or triple quotes) MUST have a matching closing quote
   - **Common issue:** Strings containing LaTeX formulas may be truncated. Example:
     - WRONG: `r"g = 2     imes` (truncated, missing closing quote)
     - CORRECT: `r"g = 2 \\times \\frac{{u_L}}{{u_c}}"`
   - **Fix strategy:**
     * Find the line mentioned in the error (e.g., "line 188")
     * Check if the string on that line is complete
     * If truncated, reconstruct the complete string
     * Ensure all LaTeX commands are properly formatted with double backslashes
   - **Verification:** Count all quotes - opening quotes must equal closing quotes

2. **NameError (undefined variable/function):**
   - Fix: Use only MANIM functions (Create, FadeIn, Write, etc.) - no imports needed
   - Check spelling of MANIM functions
   - Ensure all variables are defined before use

3. **TypeError / AttributeError:**
   - Fix: Check that MANIM objects are used correctly (e.g., `Text()` not `text()`)
   - Ensure methods are called on correct object types
   - Check parameter types match MANIM API

4. **ImportError:**
   - Fix: Remove ALL import statements - MANIM is already imported in the parent class

5. **Runtime errors:**
   - Fix: Simplify complex operations
   - Ensure mathematical operations are valid (no division by zero, valid ranges)
   - Check that coordinates are within frame bounds

6. **Layout and Positioning Issues (IMPORTANT):**
   - **CRITICAL:** Animation MUST stay in the LEFT 2/3 of the screen
   - **RIGHT 1/3 is RESERVED for text** - do NOT place animations there
   - **Correct positioning:** Use `left_area_center = LEFT * (config.frame_width / 6)` then `.move_to(left_area_center + DOWN*0.8)`
   - **AVOID:** `.to_corner(DR)`, `.to_edge(RIGHT)`, or positions that extend into right area
   - **Font size:** Long formulas should use font_size=24-28, short formulas 28-32
   - **If overlap detected:** Reduce font size AND reposition to left area center

7. **re.error / bad escape:**
   - Fix: This usually means there are unescaped backslashes in strings
   - Use raw strings: `r"text\\nmore"` instead of `"text\\nmore"`
   - Or escape backslashes: `"text\\\\nmore"` instead of `"text\\nmore"`
   - Common problematic patterns: backslash followed by invalid escape sequence (like backslash-c, backslash-x, backslash-u when not forming valid escape)
   - Solution: Replace problematic backslashes with double backslashes or use raw strings

**STRING VALIDATION CHECKLIST:**
- [ ] Every string literal starts with a quote and ends with a matching quote
- [ ] All MathTex strings use raw string prefix r
- [ ] All LaTeX commands use double backslashes: r"\\times", r"\\frac{{a}}{{b}}"
- [ ] No strings are truncated or incomplete
- [ ] Multi-line strings use triple quotes if needed (r followed by three quotes)

**FIXING STRATEGY:**
1. Identify the specific error from the error message (especially line numbers)
2. Locate the problematic line(s) in the code
3. **If it's a string error:**
   - Find the incomplete/truncated string
   - Reconstruct it completely with proper LaTeX formatting
   - Verify quote matching
4. Apply the appropriate fix based on error type
5. Ensure the fixed code:
   - Starts with `def animate(self):`
   - Has proper 4-space indentation
   - Ends with `self.wait(X)` where X is 1 or 2
   - Contains NO import statements
   - Uses only MANIM functions and valid Python syntax
   - **Maximum 100 lines of code** (including def and final wait) - keep videos concise!
   - **Maximum 4-6 animation steps** - show only the most important concepts
   - **ALL strings are complete and properly closed**
   - **Font sizes:** Formulas 24-32, Text 18-22, positioned in LEFT 2/3 area only

**CRITICAL OUTPUT REQUIREMENTS:**
- Output ONLY the raw Python code, nothing else
- DO NOT include markdown code block markers (no ```python, no ```)
- DO NOT include any explanations, comments outside code, or text before/after
- The output must be pure Python code starting with `def animate(self):` and ending with `self.wait(X)`
- Example of CORRECT output:
def animate(self):
    formula = MathTex(r"x^2", font_size=48).shift(DOWN*0.8 + LEFT*1.2)
    self.play(Write(formula))
    self.wait(1)

- Example of WRONG output (DO NOT DO THIS):
```python
def animate(self):
    ...
```
OR
Here's the fixed code:
def animate(self):
    ..."""

pro_vis_eval = """This is the video we created to introduce the above content, and I would like you to answer the following questions with ("YES" or "NO") to determine if the current video meets the requirements while maintaining structural integrity. If the answer is "NO," please provide a reason and specific improvement suggestions:

1. **Layout Check**: Is the animation positioned in the LEFT 2/3 of the screen? Does it avoid extending into the RIGHT 1/3 where text is displayed? (The right side is reserved for text content)

2. **Font Size Check**:
   - Is the mathematical formula/animation font size appropriate (24-28 for long formulas, 28-32 for short ones)?
   - Is it too large and overlapping with the right-side text?
   - If overlap occurs, suggest reducing the font size or repositioning using `left_area_center = LEFT * (config.frame_width / 6)` and `.move_to(left_area_center + DOWN*0.8)`

3. **Animation Quality**: Is the animation reasonable and mathematically strong? Does it effectively visualize the mathematical/professional content?

4. **Visibility**: Are both the visual content (animation) and text clearly visible and readable without overlap?

**IMPORTANT**: If there is ANY overlap between the left animation and right text, answer "NO" and provide specific positioning/font size corrections."""

pro_vis_rege = (
    "The code you write has the following issues, please output the updated code ONLY:"
)

gen_vis_eval = 'This is the video we created to introduce the above content, and I would like you to answer the following questions with ("YES" or "NO") to determine if the current video meets the requirements while maintaining structural integrity. If the answer is "NO," please provide a reason:  Does it convey serious subject matter? Is the image filled with vivid scenes rather than meaningless numbers, letters, and symbols? Is the image strongly relevant to the following description?'

slides_vis_eval = 'This is the video we created to introduce the above content, and I would like you to answer the following questions with ("YES" or "NO") . Is the following text works well as a caption beneath an image in a PowerPoint slide?  Is the following text explaining the image? Following text:'
