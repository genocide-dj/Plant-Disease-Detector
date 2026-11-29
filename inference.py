"""Pinned inference with notebook-compatible preprocessing."""
import base64
import io
import json
import logging
import os
from pathlib import Path
import numpy as np
from PIL import Image
import timm
import torch
from torchvision import transforms
from huggingface_hub import hf_hub_download
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from diseases import get_disease_info

MODEL_REVISION = 'bdd5d0dd60af6f4970a04ef62b3e173c2d4d98af'
DISCLAIMER = ('Experimental result for the 14 supported plants only. The model cannot '
              'verify that a photo is a supported leaf. Confirm with an agricultural expert before treatment.')


def encode_jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=85)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


class Predictor:
    def __init__(self):
        torch.set_num_threads(int(os.environ.get('TORCH_NUM_THREADS', '2')))
        labels = json.loads(Path(__file__).with_name('class_indices.json').read_text())
        self.labels = {int(k): v for k, v in labels.items()}
        if sorted(self.labels) != list(range(len(self.labels))):
            raise ValueError('Class indices must be contiguous.')
        self.threshold = float(os.environ.get('CONFIDENCE_THRESHOLD', '0.70'))
        self.margin = float(os.environ.get('CONFIDENCE_MARGIN', '0.15'))
        if not (0 <= self.threshold <= 1 and 0 <= self.margin <= 1):
            raise ValueError('Confidence settings must be between zero and one.')
        path = os.environ.get('MODEL_PATH') or hf_hub_download(
            repo_id='iAmantripathi/plant-disease-detector', filename='best_model.pth',
            revision=MODEL_REVISION)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        expected = {label: idx for idx, label in self.labels.items()}
        if checkpoint.get('class_to_idx', expected) != expected:
            raise ValueError('Checkpoint labels do not match class_indices.json.')
        self.model = timm.create_model('efficientnet_b3', pretrained=False,
                                       num_classes=len(self.labels))
        self.model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
        self.model.eval()
        self.crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
        self.tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def predict(self, image):
        crop = self.crop(image)
        batch = self.tensor(crop).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(batch), dim=1)[0]
            if not torch.isfinite(probs).all():
                raise ValueError('Model produced nonfinite probabilities.')
            values, indices = torch.topk(probs, 3)
        predictions = []
        for value, index in zip(values.tolist(), indices.tolist()):
            label = self.labels[index]
            info = get_disease_info(label)
            predictions.append(dict(
                **{'class': label}, display_name=f"{info['plant']} - {info['disease_name']}",
                confidence=round(value * 100, 2)))
        uncertain = values[0].item() < self.threshold or (values[0] - values[1]).item() < self.margin
        heatmap = None
        if not uncertain:
            try:
                with GradCAM(model=self.model, target_layers=[self.model.conv_head]) as cam:
                    mask = cam(input_tensor=batch)[0]
                overlay = show_cam_on_image(np.asarray(crop, dtype=np.float32) / 255.0,
                                            mask, use_rgb=True)
                heatmap = encode_jpeg(Image.fromarray(overlay))
            except Exception:
                logging.getLogger(__name__).exception('Heatmap generation failed')
        return dict(predictions=predictions, uncertain=uncertain,
                    message='Unable to identify this image confidently.' if uncertain else DISCLAIMER,
                    disclaimer=DISCLAIMER, original=encode_jpeg(crop), gradcam=heatmap,
                    disease_info=None if uncertain else get_disease_info(self.labels[indices[0].item()]))
