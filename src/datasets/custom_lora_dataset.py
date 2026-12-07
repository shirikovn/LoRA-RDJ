from pathlib import Path

from src.datasets.base_dataset import BaseDataset
from src.datasets.data_utils import IMG_EXTENTIONS


class CustomLoraDataset(BaseDataset):
    def __init__(
        self,
        data_path,
        target_size=1024,
        *args,
        **kwargs
    ):
        self.target_size = target_size
        index = []

        for file_path in Path(data_path).iterdir():
            if file_path.suffix.lower() in IMG_EXTENTIONS:
                txt_path = file_path.with_suffix(".txt")

                if txt_path.exists():
                    with open(txt_path, "r", encoding="utf-8") as f:
                        prompt = f.read().strip()
                else:
                    prompt = "a photo of a man"

                index.append({
                    "image_path": file_path,
                    "prompt": prompt,
                })

        super().__init__(
            index=index,
            *args,
            **kwargs
        )

    def __getitem__(self, ind):
        item = self._index[ind]

        image = self.load_object(item["image_path"])

        instance_data = {
            "pixel_values": image,
            "prompt": item["prompt"],
            "original_sizes": [self.target_size, self.target_size],
            "crop_top_lefts": [0, 0],
            "class_prompt": item["prompt"],
        }

        instance_data = self.preprocess_data(instance_data)

        return instance_data
    
class CustomLoraValDataset(BaseDataset):
    """
    Validation dataset for personalized generation.

    Used for:
    - image generation during validation
    - DINO / CLIP similarity metrics

    Must return:
    - concept (reference images of the person)
    - prompt (generation prompt)
    - class_prompt (generic class prompt)
    """

    def __init__(
        self,
        data_path,
        target_size=1024,
        *args,
        **kwargs
    ):
        self.target_size = target_size

        # prompts for validation generation
        index = [
            "a photo of a man",
            "a man wearing sunglasses",
            "a man in a business suit",
            "a man standing near the Eiffel Tower",
            "a cinematic portrait of a man",
            "a man in watercolor painting style",
            "a professional studio photo of a man",
            "a man riding a bicycle",
        ]

        # reference images of the target person
        self.images = []

        for file_path in Path(data_path).iterdir():
            if file_path.suffix.lower() in IMG_EXTENTIONS:
                image = self.load_object(file_path)
                self.images.append(image)

        if len(self.images) == 0:
            raise ValueError(
                f"No images found in validation dataset path: {data_path}"
            )

        super().__init__(
            index=index,
            *args,
            **kwargs
        )

    def __getitem__(self, ind):
        prompt_template = self._index[ind]

        instance_data = {
            # reference images for DINO / CLIP metrics
            "concept": self.images,

            # prompt for generation
            "prompt": prompt_template,

            # generic class prompt
            "class_prompt": "a photo of a man",
        }

        return instance_data
