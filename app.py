import os
import io
import json
import base64
from typing import Dict, Any

import requests
from PIL import Image
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from anthropic import Anthropic

# =========================================================
# LOAD ENV VARIABLES
# =========================================================

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

if not ANTHROPIC_API_KEY:
    raise ValueError("Missing ANTHROPIC_API_KEY in .env file")

# =========================================================
# FASTAPI SETUP
# =========================================================

app = FastAPI(title="ChartLens API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# ANTHROPIC CLIENT
# =========================================================

client = Anthropic(api_key=ANTHROPIC_API_KEY)

MODEL_NAME = "claude-haiku-4-5-20251001"

# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are ChartLens, an advanced AI trading chart analysis assistant.

Analyze the uploaded trading chart and return ONLY valid JSON.

You must identify:
- Trend direction
- Market structure
- Support and resistance levels
- Candlestick patterns
- Chart patterns
- Indicators visible on chart
- Possible setups
- Risk level
- Confidence score
- Short summary

Return this exact JSON structure:

{
  "trend": "bullish | bearish | sideways",
  "market_structure": "description",
  "support_levels": [1, 2, 3],
  "resistance_levels": [1, 2, 3],
  "patterns": ["pattern1", "pattern2"],
  "indicators": ["indicator1", "indicator2"],
  "setup": "trade setup description",
  "risk_level": "low | medium | high",
  "confidence": 0,
  "summary": "short analysis summary"
}

Rules:
- Return ONLY JSON
- No markdown
- No explanations outside JSON
- Confidence must be between 0-100
- Keep responses concise
"""

# =========================================================
# REQUEST MODEL
# =========================================================

class AnalyzeRequest(BaseModel):
    image_url: str

# =========================================================
# DOWNLOAD IMAGE
# =========================================================

def download_image(url: str) -> bytes:
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")

        if "image" not in content_type:
            raise HTTPException(
                status_code=400,
                detail="URL does not contain an image"
            )

        return response.content

    except requests.RequestException as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to download image: {str(e)}"
        )

# =========================================================
# COMPRESS IMAGE
# =========================================================

def compress_image(image_bytes: bytes) -> bytes:
    try:
        image = Image.open(io.BytesIO(image_bytes))

        # Convert RGBA to RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Resize large images
        max_size = (1200, 1200)
        image.thumbnail(max_size)

        output = io.BytesIO()

        image.save(
            output,
            format="JPEG",
            quality=70,
            optimize=True
        )

        output.seek(0)

        return output.read()

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Image compression failed: {str(e)}"
        )

# =========================================================
# CLAUDE ANALYSIS
# =========================================================

def analyze_chart(image_bytes: bytes) -> Dict[str, Any]:
    try:
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        response = client.messages.create(
            model=MODEL_NAME,
            max_tokens=1500,
            temperature=0.2,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_base64,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Analyze this chart."
                        }
                    ]
                }
            ]
        )

        result_text = response.content[0].text.strip()

        # Remove markdown if Claude adds it
        if result_text.startswith("```json"):
            result_text = result_text.replace("```json", "")

        if result_text.endswith("```"):
            result_text = result_text.replace("```", "")

        result_text = result_text.strip()

        parsed_json = json.loads(result_text)

        return parsed_json

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Claude returned invalid JSON"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Claude API error: {str(e)}"
        )

# =========================================================
# ROUTES
# =========================================================

@app.get("/")
def home():
    return {
        "success": True,
        "message": "ChartLens API is running"
    }

@app.post("/analyze")
def analyze(payload: AnalyzeRequest):
    # Step 1: Download image
    image_bytes = download_image(payload.image_url)

    # Step 2: Compress image
    compressed_image = compress_image(image_bytes)

    # Step 3: Analyze with Claude
    analysis = analyze_chart(compressed_image)

    # Step 4: Return result
    return {
        "success": True,
        "analysis": analysis
    }

# =========================================================
# RUN SERVER
# =========================================================

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=port,
        reload=True
    )
