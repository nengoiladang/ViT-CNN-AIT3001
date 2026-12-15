"""Run a paired CIFAR-10 prediction without loading the original dataset."""

import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError

from PIL import Image, ImageOps
import torch
from torchvision import transforms

from scripts.stage4 import read_json
from scripts.stage5 import attention_maps, load_model


def _decode_image(raw):
    try:
        with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as source:
            if source.width * source.height > 24_000_000:
                raise Image.DecompressionBombError
            image = ImageOps.exif_transpose(source)
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", image.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            image = image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
            image.info.clear()  # Do not echo uploaded EXIF or other metadata.
            return image
    except Image.DecompressionBombError as exc:
        raise ValueError("Ảnh quá lớn. Hãy chọn ảnh tối đa 24 triệu điểm ảnh.") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy chọn tệp PNG, JPEG hoặc WebP hợp lệ.") from exc


def _folders(main, percent, seed):
    return (main / f"vit-p{percent}-s{seed}", main / f"resnet-p{percent}-s{seed}")


def _load_pair(main, percent, seed):
    folders = _folders(main, percent, seed)
    vit, resnet = [read_json(folder / "run_config.json") for folder in folders]
    for config, name in ((vit, "VisionTransformer"), (resnet, "CifarResNet")):
        train = config["training_config"]
        if (config["model"] != name or train["fraction"] != percent / 100
                or train["data_seed"] != seed or train["train_seed"] != seed):
            raise ValueError("Unexpected training configuration")
    classes = vit["class_names"]
    if (len(classes) != 10 or len(set(classes)) != 10 or classes != resnet["class_names"]
            or vit["index_files"] != resnet["index_files"] or vit["data_config"] != resnet["data_config"]):
        raise ValueError("Mismatched class names or dataset")
    data = vit["data_config"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(data["normalization_mean"], data["normalization_std"])
    ])
    models = [load_model(folder, "cpu") for folder in folders]
    if models[0].patch_embed.grid_size != (8, 8):
        raise ValueError("Expected an 8×8 patch grid")
    epochs = [read_json(folder / "summary.json")["best_epoch"] for folder in folders]
    return models, epochs, classes, transform


def _scores(logits, classes, epoch):
    probabilities = logits[0].softmax(dim=0)
    if probabilities.shape != (len(classes),) or not torch.isfinite(probabilities).all():
        raise ValueError("Mô hình trả về phân phối xác suất không hợp lệ.")
    return {"label": classes[probabilities.argmax().item()], "probabilities": probabilities.tolist(),
            "epoch": epoch}


class Predictor:
    """Discover complete pairs, then load the requested checkpoints on first use."""

    def __init__(self, root: Path):
        self.main = Path(root) / "main"
        self.pairs = [
            (percent, seed) for percent in (10, 50, 100) for seed in range(3)
            if all((folder / filename).is_file() for folder in _folders(self.main, percent, seed)
                   for filename in ("run_config.json", "summary.json", "best.pt"))
        ]
        if not self.pairs:
            raise ValueError(f"Thiếu cặp ViT và ResNet trong {self.main}. "
                             "Hãy giải nén stage4-results.zip và kiểm tra đường dẫn.")
        self._load = lru_cache(maxsize=2)(_load_pair)

    @torch.inference_mode()
    def predict(self, raw_image: bytes, percent: int, seed: int) -> dict:
        if (percent, seed) not in self.pairs:
            raise ValueError("Không có đủ hai mô hình ở tỷ lệ dữ liệu và seed đã chọn.")
        image = _decode_image(raw_image)
        try:
            (vit, resnet), epochs, classes, transform = self._load(self.main, percent, seed)
        except (OSError, EOFError, UnpicklingError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(f"Không thể nạp cặp mô hình {percent}%, seed {seed}. "
                             "Hãy kiểm tra checkpoint và cấu hình giai đoạn 4.") from exc
        batch = transform(image).unsqueeze(0)
        logits, layers = vit(batch, return_attention=True)
        direct, rollout = attention_maps(torch.stack(layers), vit.patch_embed.grid_size)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return {
            "image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            "classes": classes,
            "vit": _scores(logits, classes, epochs[0]),
            "resnet": _scores(resnet(batch), classes, epochs[1]),
            "attention": {"direct": direct[0].tolist(), "rollout": rollout[0].tolist()},
        }
