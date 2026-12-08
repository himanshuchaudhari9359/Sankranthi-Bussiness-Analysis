
import os
import json
import logging
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=True)


# ==========================================
# 2. LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# 3. GEMINI API KEY
# ==========================================

def get_gemini_api_key() -> str:

    api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )

    if not api_key or not api_key.strip():
        raise EnvironmentError(
            f"Gemini API key not found!\n"
            f"Please check your .env file: {ENV_FILE}"
        )

    return api_key.strip()


# ==========================================
# 4. PYDANTIC SCHEMA
# ==========================================

class BusinessRegion(BaseModel):
    region: str
    relevance: str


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


# ==========================================
# 5. ANALYSIS PROMPT
# ==========================================

TASK = """
You are an expert market and cultural intelligence analyst.

Analyze cultural, business, and harvesting sentiment
for the upcoming Sankranthi festival.

Cover these five Indian states:

1. Andhra Pradesh
2. Telangana
3. Tamil Nadu
4. Kerala
5. Karnataka

TASK 1: BUSINESS REGIONS

Identify 3 to 6 important business, economic,
agricultural or industrial regions in each state.

Explain why each region is relevant to Sankranthi.

TASK 2: SENTIMENT SOURCES

Identify reliable public information sources such as:

- Government agricultural websites
- Tourism websites
- Commodity boards
- Business newspapers
- Agricultural market portals

Do not invent URLs or claim to have checked live sentiment
when no live data has been retrieved.

TASK 3: CONSOLIDATED SENTIMENT

Analyze:

- Cultural sentiment
- Harvesting sentiment
- Business sentiment
- Inter-state comparison
- Business opportunities and risks

Use cautious language where actual current data is unavailable.

Return only valid JSON matching the supplied schema.
"""


# ==========================================
# 6. BUILD GEMINI CHAIN
# ==========================================

def build_sankranthi_chain():

    api_key = get_gemini_api_key()

    logger.info("API key found. Initializing Gemini...")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        api_key=api_key,
        temperature=0.3,
        max_output_tokens=8192
    )

    parser = JsonOutputParser(
        pydantic_object=SankranthiAnalysis
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a precise JSON-only responder. "
            "Return valid JSON without Markdown."
        ),
        (
            "human",
            "{task}"
        )
    ])

    chain = prompt | llm | parser

    return chain, parser


# ==========================================
# 7. RUN SENTIMENT ANALYSIS
# ==========================================

def run_sankranthi_analysis(
    max_retries: int = 2
) -> Optional[Dict]:

    chain, parser = build_sankranthi_chain()

    task_with_schema = (
        TASK
        + "\n\n"
        + parser.get_format_instructions()
    )

    for attempt in range(1, max_retries + 1):

        try:

            logger.info(
                f"Attempt {attempt}/{max_retries}: Calling Gemini..."
            )

            result = chain.invoke({
                "task": task_with_schema
            })

            validated = SankranthiAnalysis.model_validate(result)

            logger.info("Analysis completed successfully!")

            return validated.model_dump()

        except (ValidationError, OutputParserException) as error:

            logger.warning(
                f"Output validation error: {error}"
            )

            if attempt == max_retries:
                raise

        except Exception as error:

            logger.error(
                f"Gemini API error: {type(error).__name__}: {error}"
            )

            raise

    return None


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    try:

        print("\nStarting Sankranthi Sentiment Analysis...\n")

        analysis = run_sankranthi_analysis()

        if analysis:

            print("\n========== ANALYSIS RESULT ==========\n")

            print(
                json.dumps(
                    analysis,
                    indent=4,
                    ensure_ascii=False
                )
            )

            output_file = (
                BASE_DIR / "sankranthi_sentiment_result.json"
            )

            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    analysis,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print("\nAnalysis saved successfully!")

            print(f"File location: {output_file}")

    except EnvironmentError as error:

        print(f"\nConfiguration Error: {error}")

    except Exception as error:

        print(
            f"\nFatal Error: {type(error).__name__}: {error}"
        )
