from openai import OpenAI
import torch.nn as nn
import base64
import os
from typing import Optional, Union, List


def _api_base_url():
    return os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")


def _reasoner_model():
    return os.getenv("DEEPSEEK_REASONER_MODEL", "gpt-5")


def _chat_model():
    return os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")


def _reasoning_content(message):
    if hasattr(message, "reasoning_content") and message.reasoning_content:
        return message.reasoning_content
    extra = getattr(message, "model_extra", None) or {}
    return extra.get("reasoning_content")


def _collect_stream(response):
    """Collect reasoning and answer text from an OpenAI-compatible stream."""
    reasoning_parts = []
    answer_parts = []

    for chunk in response:
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue

        delta = getattr(choices[0], "delta", None)
        if delta is None:
            continue

        reasoning = _reasoning_content(delta)
        content = getattr(delta, "content", None)
        if reasoning:
            reasoning_parts.append(reasoning)
        if content:
            answer_parts.append(content)

    reasoning = "".join(reasoning_parts) or None
    answer = "".join(answer_parts)
    return reasoning, answer


class deepseek_api_output(nn.Module):
    def __init__(self, api_key='', temperature=0.6, top_p=0.7, model_id=None):
        super(deepseek_api_output, self).__init__()
        self.client = OpenAI(base_url=_api_base_url(), api_key=api_key)
        self.temperature = temperature
        self.top_p = top_p
        self.model_id = model_id or _reasoner_model()
    
    def forward(self, content):
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": content},],stream=True,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=16384,)
        return _collect_stream(response)

class gpt4_api_output(nn.Module):
    def __init__(self, api_key='', temperature=0.6, top_p=0.7):
        super(gpt4_api_output, self).__init__()
        self.client = OpenAI(
            base_url=_api_base_url(),
            api_key=api_key
        )
        self.temperature = temperature
        self.top_p = top_p

    def forward(self, content):
        response = self.client.chat.completions.create(
            model=_chat_model(),
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": content},
            ],
            stream=True,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=16384,
        )
        reasoning, answer = _collect_stream(response)
        return None, answer





class deepseek_multimodal_api_output(nn.Module):
    def __init__(self, api_key='', temperature=0.6, top_p=0.7):
        super(deepseek_multimodal_api_output, self).__init__()
        self.client = OpenAI(base_url=_api_base_url(), api_key=api_key)
        self.temperature = temperature
        self.top_p = top_p
    
    def forward(self, content: str, image_path: Optional[Union[str, List[str]]] = None):
        user_message = {"role": "user"}
        
        if image_path:
            message_content = [{"type": "text", "text": content}]
            
            if isinstance(image_path, str):
                image_paths = [image_path]
            else:
                image_paths = image_path
            
            for img_path in image_paths:
                try:
                    with open(img_path, "rb") as image_file:
                        base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                    
                    image_format = "png"
                    if img_path.lower().endswith('.jpg') or img_path.lower().endswith('.jpeg'):
                        image_format = "jpeg"
                    elif img_path.lower().endswith('.gif'):
                        image_format = "gif"
                    elif img_path.lower().endswith('.webp'):
                        image_format = "webp"
                    
                    message_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{image_format};base64,{base64_image}"
                        }
                    })
                except Exception as e:
                    print(f"Warning: Failed to load image {img_path}: {e}")
                    continue
            
            user_message["content"] = message_content
        else:
            user_message["content"] = content
        
        response = self.client.chat.completions.create(
            model=os.getenv("DEEPSEEK_MULTIMODAL_MODEL", _chat_model()),
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                user_message
            ],
            stream=True,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=16384,
        )

        _, answer = _collect_stream(response)
        return answer
