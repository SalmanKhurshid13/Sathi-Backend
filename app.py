"""
Saathi Backend - FastAPI
Wraps the ADK multi-agent pipeline as a REST API.
Deploy this on Render (free tier).
"""

import asyncio
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.runners import InMemoryRunner
from google.genai import types
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioConnectionParams
from mcp import StdioServerParameters

load_dotenv()

app = FastAPI(title="Saathi API")

# Allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Agent Skill ───────────────────────────────────────────────────────────────
SIMPLE_EXPLAINER_SKILL = """
SKILL: explain_like_im_12
When explaining any concept, you MUST follow these rules:
1. Use short sentences (max 15 words each).
2. Avoid jargon. If you must use a technical term, immediately explain it.
3. Use ONE relatable analogy from daily Indian student life per explanation.
4. Structure: one-line summary → analogy → 3-4 sentence explanation → real example.
5. Keep total explanation under 150 words.
"""

MODEL = "groq/llama-3.3-70b-versatile"
# ── Agents ────────────────────────────────────────────────────────────────────
translator_to_english = LlmAgent(
    name="translator_to_english",
    model=MODEL,
    description="Translates Hindi/Hinglish question to English.",
    instruction="Translate the user question to clear English. Output ONLY the translation.",
    output_key="english_question",
)

tutor_agent = LlmAgent(
    name="tutor_agent",
    model=MODEL,
    description="Explains concept using Simple Explainer Skill.",
    instruction=f"""{SIMPLE_EXPLAINER_SKILL}
The student question is: {{english_question}}
Write your explanation following the skill rules exactly.""",
    output_key="draft_explanation",
)

fetch_mcp_toolset = MCPToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command="python",
            args=["-m", "mcp_server_fetch"],
        )
    )
)

verifier_agent = LlmAgent(
    name="verifier_agent",
    model=MODEL,
    description="Fact-checks explanation using MCP fetch tool.",
    instruction="""You are a safety checker for a children's education app.
Draft explanation: {draft_explanation}
Verify key facts. If accurate and safe, output UNCHANGED. If wrong, correct it.
Output ONLY the final verified explanation.""",
    tools=[fetch_mcp_toolset],
    output_key="verified_explanation",
)

translator_to_hindi = LlmAgent(
    name="translator_to_hindi",
    model=MODEL,
    description="Translates verified explanation to Hindi.",
    instruction="Translate to simple conversational Hindi for a school student: {verified_explanation}",
    output_key="final_hindi_answer",
)

quiz_agent = LlmAgent(
    name="quiz_agent",
    model=MODEL,
    description="Creates one Hindi MCQ.",
    instruction="""Write ONE Hindi multiple-choice question with 3 options (A, B, C)
and answer as 'Sahi Uttar: <letter>'.
Explanation: {final_hindi_answer}""",
    output_key="quiz_question",
)

saathi_pipeline = SequentialAgent(
    name="saathi_pipeline",
    description="Answers a student doubt in Hindi.",
    sub_agents=[
        translator_to_english,
        tutor_agent,
        verifier_agent,
        translator_to_hindi,
        quiz_agent,
    ],
)

APP_NAME = "saathi_web"
USER_ID = "web_user"

# ── API Models ────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str

class SaathiResponse(BaseModel):
    english_question: str
    explanation: str
    quiz: str
    success: bool
    error: str = ""

# ── API Endpoint ──────────────────────────────────────────────────────────────
@app.post("/ask", response_model=SaathiResponse)
async def ask_saathi(request: QuestionRequest):
    try:
        runner = InMemoryRunner(agent=saathi_pipeline, app_name=APP_NAME)
        session = await runner.session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID
        )
        msg = types.Content(
            role="user", parts=[types.Part(text=request.question)]
        )
        async for _ in runner.run_async(
            user_id=USER_ID, session_id=session.id, new_message=msg
        ):
            pass

        final = await runner.session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session.id
        )
        state = final.state

        return SaathiResponse(
            english_question=state.get("english_question", ""),
            explanation=state.get("final_hindi_answer", ""),
            quiz=state.get("quiz_question", ""),
            success=True,
        )
    except Exception as e:
        return SaathiResponse(
            english_question="",
            explanation="",
            quiz="",
            success=False,
            error=str(e),
        )

@app.get("/health")
def health():
    return {"status": "ok", "service": "Saathi API"}
