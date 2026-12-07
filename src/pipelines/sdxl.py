import torch
from diffusers import StableDiffusionXLPipeline


class SDXLPipeline:
    @staticmethod
    def from_pretrained(model, *args, **kwargs):
        """
        model -> instance of DiffusionLora

        Creates inference pipeline using already loaded
        modules from training model:
        - unet
        - vae
        - text encoders
        - tokenizers
        - scheduler
        """

        pipeline = StableDiffusionXLPipeline(
            vae=model.vae,
            text_encoder=model.text_encoder,
            text_encoder_2=model.text_encoder_2,
            tokenizer=model.tokenizer,
            tokenizer_2=model.tokenizer_2,
            unet=model.unet,
            scheduler=model.noise_scheduler,
        )

        pipeline = pipeline.to(model.device)

        return pipeline
