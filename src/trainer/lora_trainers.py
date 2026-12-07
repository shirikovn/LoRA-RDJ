import torch

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class LoraTrainer(BaseTrainer):
    """
    Trainer class for SDXL LoRA fine-tuning.
    """

    def process_batch(self, batch, train_metrics: MetricTracker):
        """
        Training step:
        - forward
        - loss calculation
        - backward
        - optimizer step
        - scheduler step
        """

        self.model.train()

        pixel_values = batch["pixel_values"].to(self.device)
        if "prompt" not in batch:
            prompt = "a photo of a man"
        else:
            prompt = batch["prompt"]

        # forward
        model_output = self.model(
            pixel_values=pixel_values,
            prompt=prompt,
            do_cfg=False,
        )

        batch.update(model_output)

        # loss
        losses = self.criterion(
            model_pred=batch["model_pred"],
            target=batch["target"],
        )

        batch.update(losses)

        # backward
        self.optimizer.zero_grad()

        batch["loss"].backward()

        self._clip_grad_norm()

        self.optimizer.step()

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        # metrics
        for loss_name in self.config.writer.loss_names:
            batch[loss_name] = batch[loss_name].mean()
            train_metrics.update(
                loss_name,
                batch[loss_name].item()
            )

        return batch

    @torch.no_grad()
    def process_evaluation_batch(self, batch, eval_metrics):
        """
        Validation step:
        generate images using inference pipeline.
        """

        self.model.eval()

        prompt = batch["prompt"]

        # image generation
        generated_images = self.pipe(
            prompt=prompt,
            num_inference_steps=self.config.validation_args.num_inference_steps,
            guidance_scale=self.config.validation_args.guidance_scale,
        ).images

        batch["generated"] = generated_images

        # metrics
        for metric in self.metrics:
            metric_result = metric(**batch)

            for k, v in metric_result.items():
                eval_metrics.update(k, v)

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Logging examples:
        - train losses
        - validation generated images
        """

        if mode == "train":
            # additional custom train logging can be added here
            pass

        else:
            prompt = batch["prompt"]

            # if prompt is list -> take first example
            if isinstance(prompt, list):
                prompt = prompt[0]

            generated_img = batch["generated"][0].resize((256, 256))

            cutted_prompt = prompt.replace(" ", "_")[:30]
            image_name = f"{mode}_images/{cutted_prompt}"

            self.writer.add_image(
                image_name,
                generated_img
            )
