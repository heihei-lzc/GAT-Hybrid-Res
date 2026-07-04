from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms as T


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Infer crack type (1..4) using a standalone classification model.")
    p.add_argument("--weights", type=str, required=True, help="Path to model_cls.pt")
    p.add_argument("--image", type=str, required=True, help="Input image path (RGB).")
    p.add_argument("--mask", type=str, default="", help="Optional merged crack mask path (L). Used if model expects 4 channels.")
    return p.parse_args()


def _build_model(arch: str, num_classes: int = 4, *, in_channels: int = 3) -> torch.nn.Module:
    arch = str(arch).lower().strip()
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        if int(in_channels) != 3:
            conv1 = m.conv1
            m.conv1 = torch.nn.Conv2d(
                int(in_channels),
                int(conv1.out_channels),
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=False,
            )
        m.fc = torch.nn.Linear(int(m.fc.in_features), int(num_classes))
        return m
    if arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=None)
        if int(in_channels) != 3:
            conv0 = m.features[0][0]
            m.features[0][0] = torch.nn.Conv2d(
                int(in_channels),
                int(conv0.out_channels),
                kernel_size=conv0.kernel_size,
                stride=conv0.stride,
                padding=conv0.padding,
                bias=False,
            )
        m.classifier[-1] = torch.nn.Linear(int(m.classifier[-1].in_features), int(num_classes))
        return m
    raise ValueError("unsupported arch")


@torch.no_grad()
def main() -> None:
    args = _parse_args()
    ckpt = torch.load(args.weights, map_location="cpu")
    arch = str(ckpt.get("arch", "mobilenet_v3_small"))
    image_size = int(ckpt.get("image_size", 160))
    in_channels = int(ckpt.get("in_channels", 3))
    id2name = ckpt.get("id2name", {0: "horizontal", 1: "vertical", 2: "diagonal", 3: "grid"})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(arch, num_classes=4, in_channels=in_channels).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    tf_img = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tf_mask = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),  # [1,H,W] in [0,1]
        ]
    )

    ip = Path(args.image).expanduser().resolve()
    img = Image.open(ip).convert("RGB")
    x3 = tf_img(img)
    if int(in_channels) == 4:
        if str(args.mask).strip():
            mp = Path(args.mask).expanduser().resolve()
            m = Image.open(mp).convert("L")
            m1 = tf_mask(m)
        else:
            # fallback: empty mask
            m1 = torch.zeros((1, int(image_size), int(image_size)), dtype=torch.float32)
        x = torch.cat([x3, m1], dim=0).unsqueeze(0).to(device)
    else:
        x = x3.unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=-1)[0].detach().cpu()
    pred = int(probs.argmax().item())
    conf = float(probs[pred].item())

    # Output: label id in 1..4 to match LabelMe convention
    print(f"pred_type_id={pred+1} pred_name={id2name.get(pred, str(pred))} conf={conf:.4f}")


if __name__ == "__main__":
    main()

