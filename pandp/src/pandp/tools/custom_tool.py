import base64
import mimetypes
import os
from pathlib import Path
from typing import Type

from crewai.tools import BaseTool
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()


class ImageDescriptionInput(BaseModel):
    """Input schema for ImageDescriptionTool."""

    image_path: str = Field(
        ...,
        description="Absolute or relative path to the image file that should be described.",
    )
    question: str = Field(
        default=(
            "Describe this figure in exhaustive detail. It is a plot produced by a "
            "Lotka-Volterra predator-prey (Coloured Petri Net) simulation. Report axis "
            "labels and ranges, every curve/series and its colour, legend entries, "
            "oscillation behaviour, peaks/troughs, phase relationship between predator "
            "and prey, and anything unusual."
        ),
        description="What the vision model should focus on when describing the image.",
    )


class ImageDescriptionTool(BaseTool):
    name: str = "Image Description Tool"
    description: str = (
        "Sends an image file to a vision-capable language model and returns a detailed "
        "textual description of what the image contains. Use this to 'look at' plots, "
        "charts and figures."
    )
    args_schema: Type[BaseModel] = ImageDescriptionInput

    def _run(self, image_path: str, question: str = "") -> str:
        path = Path(image_path).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.exists():
            return f"ERROR: image file not found at '{path}'."

        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode("utf-8")
        data_url = f"data:{mime};base64,{data}"

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        image_model = os.getenv("IMAGE_MODEL", os.getenv("MODEL", "gpt-4o-mini"))

        if not api_key:
            return "ERROR: OPENAI_API_KEY is not set."

        client = OpenAI(api_key=api_key, base_url=base_url)

        prompt = question or ImageDescriptionInput.model_fields["question"].default

        try:
            response = client.chat.completions.create(
                model=image_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                temperature=0.2,
            )
        except Exception as exc:  # noqa: BLE001 - surface the failure to the agent
            return f"ERROR: vision model call failed: {exc}"

        return response.choices[0].message.content or "ERROR: empty response from vision model."
