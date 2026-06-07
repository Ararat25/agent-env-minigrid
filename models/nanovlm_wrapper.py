import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from models.config import VLMConfig
from models.vision_language_model import VisionLanguageModel


ACTION_NAMES = ["left", "right", "forward", "done"]
ACTION_TO_NAME = {i: n for i, n in enumerate(ACTION_NAMES)}
NAME_TO_ACTION = {n: i for i, n in enumerate(ACTION_NAMES)}


class NanoVLMWrapper(nn.Module):
    def __init__(self, cfg=None, load_backbone=True):
        super().__init__()
        if cfg is None:
            cfg = VLMConfig(vit_img_size=224, vit_model_type="google/siglip-base-patch16-224",
                            lm_model_type="HuggingFaceTB/SmolLM2-135M",
                            lm_tokenizer="HuggingFaceTB/cosmo2-tokenizer",
                            lm_hidden_dim=576, lm_n_heads=9, lm_n_kv_heads=3,
                            lm_n_blocks=30, lm_inter_dim=1536,
                            lm_base_vocab_size=49152, extra_token_amount=66,
                            lm_vocab_size=49218,
                            mp_pixel_shuffle_factor=2)
        self.cfg = cfg
        self.vlm = VisionLanguageModel(cfg, load_backbone=load_backbone)
        self.img_transform = T.Compose([
            T.Resize((cfg.vit_img_size, cfg.vit_img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        with torch.no_grad():
            action_ids = []
            for name in ACTION_NAMES:
                tokens = self.vlm.tokenizer.encode(name, add_special_tokens=False)
                action_ids.append(tokens[0] if tokens else 0)
            self.register_buffer("action_token_ids", torch.tensor(action_ids, dtype=torch.long))

        self.prompt_ids = None
        self._init_prompt()

    @property
    def device(self):
        return next(self.vlm.decoder.parameters()).device

    def _init_prompt(self):
        prompt = " What action to take?"
        tokens = self.vlm.tokenizer.encode(prompt, add_special_tokens=False)
        self.prompt_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)

    def _process_image(self, image, device=None):
        if isinstance(image, torch.Tensor):
            if image.dim() == 3:
                if image.shape[0] in (3, 1):
                    image = image.permute(1, 2, 0)
            arr = image.cpu().numpy()
            if arr.dtype in (np.float16, np.float32, np.float64):
                arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
                arr = (arr * 255).astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            image = Image.fromarray(arr).convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.dtype in (np.float16, np.float32, np.float64):
                image = (image * 255).astype(np.uint8)
            if image.ndim == 2:
                image = np.stack([image] * 3, axis=-1)
            image = Image.fromarray(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.fromarray(np.array(image)).convert("RGB")
        pixel_values = self.img_transform(image).unsqueeze(0)
        if device is not None:
            pixel_values = pixel_values.to(device)
        return pixel_values

    def _embed_input(self, pixel_values, input_ids=None):
        image_embd = self.vlm.vision_encoder(pixel_values)
        image_embd = self.vlm.MP(image_embd)

        if input_ids is None:
            input_ids = self.prompt_ids.to(pixel_values.device)
            input_ids = input_ids.expand(pixel_values.size(0), -1)

        token_embd = self.vlm.decoder.token_embedding(input_ids)
        return torch.cat([image_embd, token_embd], dim=1)

    def forward(self, pixel_values, input_ids=None, labels=None):
        if input_ids is None:
            input_ids = self.prompt_ids.to(pixel_values.device)
            input_ids = input_ids.expand(pixel_values.size(0), -1)

        combined_embd = self._embed_input(pixel_values, input_ids)
        logits, _ = self.vlm.decoder(combined_embd)
        logits = self.vlm.decoder.head(logits)

        loss = None
        if labels is not None:
            full_labels = torch.full_like(logits[:, :, 0], -100, dtype=torch.long, device=logits.device)
            if labels.dim() == 1:
                labels = labels.unsqueeze(1)
            full_labels[:, -labels.size(1):] = labels
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), full_labels.reshape(-1), ignore_index=-100)

        return logits, loss

    @torch.no_grad()
    def predict_action(self, image, prompt=None):
        pixel_values = self._process_image(image, device=self.device)
        logits, _ = self.forward(pixel_values)
        last_logits = logits[0, -1, :]
        action_logits = last_logits[self.action_token_ids]
        return ACTION_NAMES[torch.argmax(action_logits).item()]

    @torch.no_grad()
    def predict_action_logits(self, image, prompt=None):
        pixel_values = self._process_image(image, device=self.device)
        logits, _ = self.forward(pixel_values)
        last_logits = logits[0, -1, :]
        action_logits = last_logits[self.action_token_ids]
        probs = F.softmax(action_logits, dim=-1)
        return ACTION_NAMES[torch.argmax(probs).item()], probs.tolist()

    @torch.no_grad()
    def generate_actions_batch(self, images, prompt=None):
        batch_pixels = torch.cat([self._process_image(img, device=self.device) for img in images], dim=0)
        logits, _ = self.forward(batch_pixels)
        last_logits = logits[:, -1, :]
        best_ids = torch.argmax(last_logits[:, self.action_token_ids], dim=-1)
        return [ACTION_NAMES[idx.item()] for idx in best_ids]

    def compute_action_loss(self, images, target_actions, prompt=None):
        batch_pixels = torch.cat([self._process_image(img, device=self.device) for img in images], dim=0)

        target_ids = []
        for a in target_actions:
            tokens = self.vlm.tokenizer.encode(a, add_special_tokens=False)
            target_ids.append(tokens[0] if tokens else 0)
        target_ids = torch.tensor(target_ids, dtype=torch.long, device=batch_pixels.device)

        _, loss = self.forward(batch_pixels, labels=target_ids)
        return loss

    def get_action_logits(self, pixel_values):
        logits, _ = self.forward(pixel_values)
        return logits[:, -1, self.action_token_ids]
