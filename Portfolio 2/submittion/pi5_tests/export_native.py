"""Export the two distilled models to ONNX for the Pi 5 RAM benchmark.

Run from Assignment 2 so datasets/EuroSAT_split.zip and models_dist/ resolve.
Create the output directory first. Requires torch, numpy, Pillow, onnx,
and onnxruntime. The script checks ONNX logits against TorchScript and saves
one prepared NCHW input alongside the two exported models.

    python ../submittion/pi5_tests/export_native.py /absolute/path/to/output

The output directory must also contain native_ram.cpp to package the
benchmark. Copy the resulting archive to the Pi and compile the C++ runner.
"""

from io import BytesIO
from pathlib import Path
import sys
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

torch.set_num_threads(2)
stage = Path(sys.argv[1])
with zipfile.ZipFile("datasets/EuroSAT_split.zip") as z:
    name = next(n for n in z.namelist() if n.startswith("EuroSAT_split/test/") and n.endswith(".jpg"))
    with Image.open(BytesIO(z.read(name))) as image:
        pixels = np.array(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
sample = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
sample.sub_(torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)).div_(torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))
sample = sample.unsqueeze(0).contiguous()
sample.numpy().astype("<f4").tofile(stage / "input_f32.bin")
exports = []
for name in ("mobilenet_v3_small_distilled", "shufflenet_v2_x0_5_distilled"):
    net = torch.jit.load(f"models_dist/{name}.pt", map_location="cpu").eval()
    output = stage / f"{name}.onnx"
    with torch.no_grad():
        expected = net(sample).numpy()
        torch.onnx.export(net, (sample,), str(output), dynamo=False, opset_version=17,
                          input_names=["pixels"], output_names=["logits"])
    onnx.checker.check_model(str(output))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    result = session.run(["logits"], {"pixels": sample.numpy()})[0]
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)
    print(f"{output.name}: verified shape {result.shape}, max logit error {np.max(np.abs(result-expected)):.6g}")
    exports.append(output)
with zipfile.ZipFile(stage / "pi5_native_ram.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for file in [stage / "native_ram.cpp", stage / "input_f32.bin", *exports]:
        z.write(file, file.name)
