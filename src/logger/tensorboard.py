from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.tensorboard import SummaryWriter
from PIL import Image
from torchvision import transforms


class TensorBoardWriter:
    def __init__(
        self,
        logger,
        project_config,
        project_name,
        log_dir="runs",
        run_name=None,
        **kwargs,
    ):
        run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")

        self.log_path = Path(log_dir) / project_name / run_name
        self.writer = SummaryWriter(log_dir=str(self.log_path))

        self.logger = logger
        self.step = 0
        self.mode = ""
        self.timer = datetime.now()

        # логируем конфиг
        self.add_text("config", str(project_config))

    def set_step(self, step, mode="train"):
        self.mode = mode
        previous_step = self.step
        self.step = step

        if step == 0:
            self.timer = datetime.now()
        else:
            duration = datetime.now() - self.timer
            self.add_scalar(
                "general/steps_per_sec",
                (self.step - previous_step) / duration.total_seconds(),
            )
            self.timer = datetime.now()

    def _tag(self, name):
        return f"{self.mode}/{name}" if self.mode else name

    def add_scalar(self, scalar_name, scalar):
        self.writer.add_scalar(self._tag(scalar_name), scalar, self.step)

    def add_scalars(self, scalars):
        for k, v in scalars.items():
            self.add_scalar(k, v)

    
    def add_image(self, image_name, image):
        if isinstance(image, Image.Image):
            image = transforms.ToTensor()(image)

        elif isinstance(image, np.ndarray):
            if image.ndim == 3:
                image = torch.from_numpy(image).permute(2, 0, 1)

        self.writer.add_image(self._tag(image_name), image, self.step)

    def add_images(self, images_name, images):
        imgs = []
        for img in images:
            if isinstance(img, np.ndarray) and img.ndim == 3:
                img = torch.from_numpy(img).permute(2, 0, 1)
            imgs.append(img)
        self.writer.add_images(self._tag(images_name), torch.stack(imgs), self.step)

    def add_audio(self, audio_name, audio, sample_rate=44100):
        audio = audio.detach().cpu()
        self.writer.add_audio(self._tag(audio_name), audio, self.step, sample_rate)

    def add_text(self, text_name, text):
        self.writer.add_text(self._tag(text_name), text, self.step)

    def add_histogram(self, hist_name, values_for_hist, bins="auto"):
        values = values_for_hist.detach().cpu().numpy()
        self.writer.add_histogram(self._tag(hist_name), values, self.step)

    def add_table(self, table_name, table: pd.DataFrame):
        # TensorBoard напрямую не поддерживает DataFrame → делаем текст
        self.writer.add_text(
            self._tag(table_name),
            table.to_markdown(),
            self.step,
        )

    def close(self):
        self.writer.close()
