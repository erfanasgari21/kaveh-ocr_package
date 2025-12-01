import os
from threading import Thread
from typing import Generator, Optional


import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TextIteratorStreamer,
)

DEFAULT_PROMPT = "Extract the text from the above document as if you were reading it naturally. Return the tables in html format. Return the equations in LaTeX representation. If there is an image in the document and image caption is not present, add a small description of the image inside the <img></img> tag; otherwise, add the image caption inside <img></img>. Watermarks should be wrapped in brackets. Ex: <watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in brackets. Ex: <page_number>14</page_number> or <page_number>9/22</page_number>. Prefer using ☐ and ☑ for check boxes."


class KavehOCR:
    """
    A streaming OCR pipeline for the Nanonets Qwen2.5 VL model.
    """

    def __init__(
        self,
        model_id: str = "nanonets/Nanonets-OCR2-3B",
        model_dir: str = "./models",
        default_prompt: Optional[str] = DEFAULT_PROMPT,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_id = model_id
        self.model_dir = model_dir
        self.default_prompt = default_prompt
        self.device = device
        self.dtype = dtype

        os.makedirs(model_dir, exist_ok=True)

        # Local model path
        local_path = os.path.join(model_dir, model_id.split("/")[-1])

        # Load model (download if necessary)
        print("🔍 Loading model...")
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                local_path if os.path.exists(local_path) else model_id,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            .to(device)
            .eval()
        )

        # Processor
        self.processor = AutoProcessor.from_pretrained(
            local_path if os.path.exists(local_path) else model_id,
            trust_remote_code=True,
        )

    def stream(
        self, image_path: str, prompt: Optional[str] = None, max_new_tokens: int = 1024
    ) -> Generator[str, None, None]:

        actual_prompt = prompt or self.default_prompt or ""

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": actual_prompt},
                ],
            }
        ]

        # Chat template
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Process image
        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        # Streaming
        streamer = TextIteratorStreamer(
            self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        generation_kwargs = dict(
            inputs, streamer=streamer, max_new_tokens=max_new_tokens
        )

        # Run generation in thread
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        buffer = ""
        for new_text in streamer:
            buffer += new_text
            buffer = buffer.replace("<|im_end|>", "")
            yield buffer

        return buffer

    def __call__(
        self, image_path: str, prompt: Optional[str] = None, max_new_tokens: int = 1024
    ) -> str:
        gen = self.stream(image_path, prompt, max_new_tokens)
        chunks = list(gen)
        final = chunks[-1] if chunks else ""
        return final
