from torch import nn
import torch
import torch.nn.functional as F

from diffusers import StableDiffusionXLPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model


class DiffusionLora(nn.Module):
    def __init__(
        self,
        pretrained_model_name_or_path,
        rank,
        lora_modules,
        init_lora_weights,
        weight_dtype,
        device,
        target_size=1024
    ):
        super().__init__()

        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.target_size = target_size
        self.device = device
        self.lora_rank = rank
        self.lora_modules = lora_modules
        self.init_lora_weights = init_lora_weights

        # dtype
        if weight_dtype == "fp16":
            self.weight_dtype = torch.float16
        elif weight_dtype == "bf16":
            self.weight_dtype = torch.bfloat16
        else:
            self.weight_dtype = torch.float32

        # load full SDXL pipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(
            self.pretrained_model_name_or_path,
            torch_dtype=self.weight_dtype,
        ).to(self.device)

        pipe.enable_xformers_memory_efficient_attention()

        # modules
        self.tokenizer = pipe.tokenizer
        self.tokenizer_2 = pipe.tokenizer_2

        self.text_encoder = pipe.text_encoder
        self.text_encoder_2 = pipe.text_encoder_2

        self.noise_scheduler = DDPMScheduler.from_config(
            pipe.scheduler.config
        )

        self.vae = pipe.vae
        self.unet = pipe.unet

    def prepare_for_training(self):
        # freeze modules
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)

        # move frozen modules to dtype
        self.vae.to(dtype=self.weight_dtype)
        self.text_encoder.to(dtype=self.weight_dtype)
        self.text_encoder_2.to(dtype=self.weight_dtype)

        # LoRA config
        lora_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_rank,
            target_modules=self.lora_modules,
            init_lora_weights=self.init_lora_weights,
        )

        # apply LoRA to UNet
        self.unet = get_peft_model(self.unet, lora_config)

        self.unet.enable_gradient_checkpointing()
        self.unet.train()

    def get_trainable_params(self, config):
        trainable_params = [
            {
                "params": self.unet.parameters(),
                "lr": config.lr_for_unet,
                "name": "unet_lora"
            }
        ]
        return trainable_params

    def get_state_dict(self):
        return self.unet.state_dict()

    def load_state_dict_(self, state_dict):
        self.unet.load_state_dict(state_dict, strict=False)

    def forward(self, pixel_values, prompt, do_cfg=False, *args, **kwargs):
        """
        pixel_values: torch.Tensor [bs, 3, H, W]
        prompt: list[str]
        do_cfg: classifier free guidance flag
        """

        batch_size = pixel_values.shape[0]

        pixel_values = pixel_values.to(
            self.device,
            dtype=self.weight_dtype
        )

        # VAE -> latents
        with torch.no_grad():
            latents = self.vae.encode(pixel_values).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor

        # tokenize prompts
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt"
        ).to(self.device)

        text_inputs_2 = self.tokenizer_2(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer_2.model_max_length,
            return_tensors="pt"
        ).to(self.device)

        # text encoders
        with torch.no_grad():
            out1 = self.text_encoder(
                text_inputs.input_ids,
                output_hidden_states=True
            )

            out2 = self.text_encoder_2(
                text_inputs_2.input_ids,
                output_hidden_states=True
            )

        prompt_embeds = torch.cat(
            [out1.hidden_states[-2], out2.hidden_states[-2]],
            dim=-1
        )

        pooled_prompt_embeds = out2[0]

        # SDXL time ids
        time_ids = torch.tensor(
            [[
                self.target_size,
                self.target_size,
                0,
                0,
                self.target_size,
                self.target_size
            ]],
            device=self.device,
            dtype=self.weight_dtype
        ).repeat(batch_size, 1)

        # diffusion noise
        noise = torch.randn_like(latents)

        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=self.device
        ).long()

        noisy_latents = self.noise_scheduler.add_noise(
            latents,
            noise,
            timesteps
        )

        # UNet forward
        model_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs={
                "text_embeds": pooled_prompt_embeds,
                "time_ids": time_ids
            }
        ).sample

        return {
            "model_pred": model_pred,
            "target": noise,
        }
