from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

from rally_coach.models import AnalysisConfig

T = TypeVar("T", bound=BaseModel)


def _image_content(path: Path) -> dict:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}


class OpenAIClient:
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.client = OpenAI()

    def parse_with_images(self, prompt: str, text_payload: str, image_paths: list[Path], schema: type[T]) -> T:
        content = [{"type": "input_text", "text": f"{prompt}\n\nContext JSON:\n{text_payload}"}]
        content.extend(_image_content(path) for path in image_paths if path and path.exists())
        kwargs = {
            "model": self.config.model,
            "input": [{"role": "user", "content": content}],
            "text_format": schema,
            "reasoning": {"effort": self.config.reasoning_effort},
        }
        try:
            response = self.client.responses.parse(**kwargs)
        except TypeError:
            kwargs.pop("reasoning", None)
            response = self.client.responses.parse(**kwargs)
        return response.output_parsed

    def parse_text(self, prompt: str, payload: dict, schema: type[T]) -> T:
        kwargs = {
            "model": self.config.model,
            "input": [{"role": "user", "content": prompt + "\n\nContext JSON:\n" + json.dumps(payload, indent=2)}],
            "text_format": schema,
            "reasoning": {"effort": self.config.reasoning_effort},
        }
        try:
            response = self.client.responses.parse(**kwargs)
        except TypeError:
            kwargs.pop("reasoning", None)
            response = self.client.responses.parse(**kwargs)
        return response.output_parsed
