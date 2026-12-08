from pathlib import Path

import torch
from PIL import Image

from .base_agent import BaseAgent, SkillDecision


STATE_QUESTION = ("Is the cabinet's middle drawer currently open or closed? "
                  "Answer exactly one word: open, closed, or uncertain.")


class QwenVLAgent(BaseAgent):
    def __init__(self, checkpoint="Qwen/Qwen2.5-VL-3B-Instruct", revision=None, device="cuda"):
        self.checkpoint = checkpoint
        self.requested_revision = revision
        self.revision = None
        self.device = device
        self.model = None
        self.processor = None

    def load(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        snapshot = Path(snapshot_download(repo_id=self.checkpoint, revision=self.requested_revision))
        self.revision = snapshot.name
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            snapshot, torch_dtype="auto", local_files_only=True
        ).to(self.device).eval()

    def get_metadata(self):
        return {"model": self.checkpoint, "revision": self.revision, "device": self.device,
                "dtype": str(self.model.dtype), "do_sample": False, "max_new_tokens": 48}

    def decide(self, goal, images, candidates):
        if not goal.strip() or not candidates:
            raise ValueError("A goal and candidate skills are required")
        question = (f"Goal: {goal}\nBased on the current views, select the next skill. "
                    "Return exactly one skill ID from the following list, without explanation.\n"
                    + "\n".join(candidates))
        raw, prompt = self.answer(question, images)
        skill = raw.strip()
        return SkillDecision(raw, skill if skill in candidates else None, prompt=prompt)

    def answer(self, question, images):
        named = [(name, images[name]) for name in ("camera_main", "camera_wrist") if name in images]
        return self.answer_images(question, named)

    def answer_text(self, question):
        return self._generate([{"type": "text", "text": question}], [])

    def answer_images(self, question, named_images):
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before inference")
        content = []
        views = []
        for name, image in named_images:
            content.extend([{"type": "text", "text": name}, {"type": "image"}])
            views.append(Image.fromarray(image))
        if not views:
            raise ValueError("At least one named camera view is required")
        content.append({"type": "text", "text": question})
        return self._generate(content, views)

    @torch.inference_mode()
    def _generate(self, content, views):
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        batch = self.processor(text=[prompt], images=views or None, return_tensors="pt").to(self.device)
        ids = self.model.generate(**batch, do_sample=False, max_new_tokens=48)
        completion = ids[:, batch["input_ids"].shape[1]:].cpu()
        raw = self.processor.batch_decode(completion, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0]
        return raw, prompt
