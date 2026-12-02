"""Differentiable box-prompted EfficientViT-SAM-L0, decoder-only training."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

MODEL_NAME = "efficientvit-sam-l0"


def prompt_geometry(hw, box, long_side=1024):
    """Match the official predictor's rounded ResizeLongestSide geometry."""
    h, w = hw
    scale = long_side / max(h, w)
    nh, nw = int(h * scale + 0.5), int(w * scale + 0.5)
    box = torch.as_tensor(box, dtype=torch.float32).reshape(1, 4)
    return (nh, nw), box * box.new_tensor([nw / w, nh / h, nw / w, nh / h])


class Student(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam
        if tuple(sam.image_size) != (1024, 512):
            raise ValueError("Expected EfficientViT-SAM-L0 image geometry (1024, 512)")
        self.sam.requires_grad_(False)
        self.sam.mask_decoder.requires_grad_(True)
        self.train(True)

    @classmethod
    def from_pretrained(cls, checkpoint, decoder_init="pretrained"):
        if decoder_init not in ("pretrained", "random"):
            raise ValueError(f"Invalid decoder_init: {decoder_init}")
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        sam = create_efficientvit_sam_model(MODEL_NAME, pretrained=True,
                                            weight_url=str(checkpoint))
        if decoder_init == "random":
            # Construct a fresh decoder, including embeddings and all nested layers.
            sam.mask_decoder = create_efficientvit_sam_model(
                MODEL_NAME, pretrained=False
            ).mask_decoder
        return cls(sam)

    def train(self, mode=True):
        super().train(mode)
        self.sam.image_encoder.eval()
        self.sam.prompt_encoder.eval()
        return self

    def forward(self, samples):
        """Return a list of native HxW logits, one box/object per sample.

        SAM's decoder expects one image embedding per call (it repeats embeddings
        internally for multiple prompts); do not pass B independent images to it.
        """
        device = next(self.sam.parameters()).device
        images = torch.stack([self.sam.transform(s["image"]) for s in samples]).to(device)
        # no_grad, NOT inference_mode: trainable decoder needs to save these tensors.
        with torch.no_grad():
            embeddings = self.sam.image_encoder(images)
            pe = self.sam.prompt_encoder.get_dense_pe()
        outputs = []
        for s, embedding in zip(samples, embeddings):
            hw = s["image"].shape[:2]
            input_size, box = prompt_geometry(hw, s["box"])
            with torch.no_grad():
                sparse, dense = self.sam.prompt_encoder(points=None, boxes=box.to(device), masks=None)
            low_res, _ = self.sam.mask_decoder(
                image_embeddings=embedding.unsqueeze(0), image_pe=pe,
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            # Float32 interpolation and loss even when decoder uses autocast.
            logits = self.sam.postprocess_masks(low_res.float(), input_size, hw)
            outputs.append(logits[0, 0])
        return outputs
