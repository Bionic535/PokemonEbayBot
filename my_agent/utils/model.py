import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.rate_limiters import InMemoryRateLimiter
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("\nCRITICAL ERROR: OPENAI_API_KEY not found in environment variables!")

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.3,
    check_every_n_seconds=1,
    max_bucket_size=1,
)


model = ChatOpenAI(
    model="gpt-6-luna",
    api_key=api_key,
    temperature=0,
    max_tokens=4096,
    reasoning_effort="none",
    rate_limiter=rate_limiter,
)
