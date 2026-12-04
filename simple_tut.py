"""
Sankranthi Cultural + Business + Harvesting Sentiment Analysis
LangChain + Gemini | Complete Working Version
"""

import os
import json
import logging
from typing import Dict, Any, Optional
#from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

# Load environment variables from .env
#load_dotenv()

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ---------- Secure Config ----------
def get_gemini_api_key() -> str:
    # key = os.getenv("GOOGLE_API_KEY")
    # if not key:
    #     raise EnvironmentError(
    #         "GOOGLE_API_KEY not found. Please set it in .env file"
    #     )
    return key

# ---------- Pydantic Schema ----------
class BusinessRegion(BaseModel):
    region: str = Field(..., description="Name of the business/agri region")
    relevance: str = Field(..., description="Why relevant to Sankranthi")

class SentimentSource(BaseModel):
    url_or_domain: str
    region_or_state: str
    data_type: str
    notes: str

class ConsolidatedSentiment(BaseModel):
    cultural: str
    harvesting: str
    business: str
    inter_state_comparison: str
    opportunities_risks: str

class SankranthiAnalysis(BaseModel):
    festival: str = "Sankranthi"
    states_covered: list[str]
    business_regions: Dict[str, list[BusinessRegion]]
    sentiment_sources: list[SentimentSource]
    consolidated_sentiment: ConsolidatedSentiment
    confidence_notes: str

# ---------- CoT Prompt ----------
COT_PROMPT = """You are an expert market and cultural intelligence analyst specializing in South Indian festivals and regional economies.

Task: Analyze cultural, business, and harvesting sentiment for the upcoming Sankranthi festival (also known as Pongal, Makara Sankranti, etc.) across Andhra Pradesh, Telangana, Tamil Nadu, Kerala, and Karnataka.

Follow this exact Chain-of-Thought process. Reason step-by-step. Do not skip any step. At the end, output ONLY valid JSON matching the specified schema. No additional commentary outside the JSON.

Step 1 – Identify Business Regions (sub-task a):
- List the five states: Andhra Pradesh, Telangana, Tamil Nadu, Kerala, Karnataka.
- For each state, identify 3–6 key business / economic / agricultural regions or clusters relevant to Sankranthi.
- Consider major cities, agri-belts, industrial corridors, and festival-linked commercial hubs.

Step 2 – Identify Sentiment Sources (sub-task b):
- List high-quality public websites/portals that provide business or agricultural sentiment related to Sankranthi.
- Prefer government agri sites, tourism sites, commodity boards, business newspapers etc.

Step 3 – Consolidate Sentiment Analysis (sub-task c):
- Synthesize cultural, harvesting and business sentiment.
- Highlight inter-state differences and opportunities/risks.

Output ONLY valid JSON using this schema:

{{
  "festival": "Sankranthi",
  "states_covered": ["Andhra Pradesh", "Telangana", "Tamil Nadu", "Kerala", "Karnataka"],
  "business_regions": {{
    "Andhra Pradesh": [{{"region": "...", "relevance": "..."}}],
    "Telangana": [],
    "Tamil Nadu": [],
    "Kerala": [],
    "Karnataka": []
  }},
  "sentiment_sources": [
    {{"url_or_domain": "...", "region_or_state": "...", "data_type": "...", "notes": "..."}}
  ],
  "consolidated_sentiment": {{
    "cultural": "...",
    "harvesting": "...",
    "business": "...",
    "inter_state_comparison": "...",
    "opportunities_risks": "..."
  }},
  "confidence_notes": "..."
}}
"""

# ---------- Build Chain ----------
def build_sankranthi_chain(model_name: str = "gemini-3.5-flash-lite"):
    #api_key = get_gemini_api_key()

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key="AQ.Ab8RN6KeSRQO89aNk4oclULqIQi2K7LtAP3QmUjXUGXRR_Jm5g",
        temperature=0.3,
        max_output_tokens=8192,
    )

    parser = JsonOutputParser(pydantic_object=SankranthiAnalysis)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a precise JSON-only responder. Always output only valid JSON."),
        ("human", COT_PROMPT)
    ])

    chain = prompt | llm | parser
    return chain

# ---------- Run with Error Handling ----------
def run_sankranthi_analysis(model_name: str = "gemini-3.5-flash-lite", max_retries: int = 2) -> Optional[Dict[str, Any]]:
    chain = build_sankranthi_chain(model_name)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Attempt {attempt}/{max_retries} – Calling Gemini...")
            result = chain.invoke({})
            
            validated = SankranthiAnalysis.model_validate(result)
            logger.info("✓ Analysis completed successfully")
            return validated.model_dump()

        except ValidationError as ve:
            logger.warning(f"Validation error (attempt {attempt}): {ve}")
        except OutputParserException as ope:
            logger.warning(f"Parser error (attempt {attempt}): {ope}")
        except Exception as e:
            logger.error(f"Error (attempt {attempt}): {type(e).__name__}: {e}")
            if attempt == max_retries:
                raise

    return None

# ---------- Main ----------
if __name__ == "__main__":
    try:
        print("Starting Sankranthi Sentiment Analysis...\n")
        analysis = run_sankranthi_analysis()

        if analysis:
            print(json.dumps(analysis, indent=2, ensure_ascii=False))

            with open("sankranthi_sentiment_result.json", "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print("\n✓ Result also saved to: sankranthi_sentiment_result.json")
        else:
            print("Failed to generate valid analysis.")

    except EnvironmentError as e:
        print(f"Configuration Error: {e}")
    except Exception as e:
        print(f"Fatal Error: {e}")