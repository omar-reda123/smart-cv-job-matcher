#imports
import time
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import settings
from src.logger import logger
from src.matcher import JobMatch


#structure of llm output using pydantic, not dataclass to suit the gemini-api.
class JobAnalysis(BaseModel):
    fit_score:int=Field(ge=0, le=100, description="A score from 0 to 100 describing the matching between cv and this job.")
    is_relevant: bool = Field(description="Is this job relevant to the cv or not.")
    match_reasons: list[str] = Field(description="Why this cv matches this job.")
    missing_skills: list[str] = Field(description="What is missing in this cv to match this job.")
    cv_tailoring_tips: list[str] = Field(description="2-3 concrete tips to tailor this CV for this specific job.")
#prompt
SYSTEM_PROMPT = """
You are a senior technical recruiter and ATS evaluation specialist.
Compare the candidate's CV against the target job posting objectively.
Base every match reason and missing skill strictly on explicit evidence in the CV—never assume unstated skills.
Mark is_relevant=False if the job belongs to an unrelated domain (e.g., healthcare, administrative, or non-technical roles for an engineering CV).
""".strip()

#analyzer class
class JobAnalyzer:
    def __init__(self) -> None:
        self.client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value()
        )
        self.model = settings.gemini_model
    def analyze(self, cv_text: str, job: JobMatch) -> JobAnalysis:
        prompt = f"""
<candidate_cv>
{cv_text.strip()[:3500]}
</candidate_cv>

<target_job>
Title: {job.title}
Company: {job.company}
Required Skills: {job.skills}
Experience Required: {job.experience}
Description: {job.description[:1500]}
</target_job>
""".strip()

        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=JobAnalysis,
                temperature=0.2,
            ),
        )
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Analyzed '{job.title}' in {latency_ms:.2f} ms")

        if isinstance(response.parsed, JobAnalysis):
            return response.parsed
        if response.text:
            return JobAnalysis.model_validate_json(response.text)

        raise ValueError(f"Empty structured response from Gemini for '{job.title}'.")
    
