"""Run with the dedicated RVC interpreter only."""

import sys
from pathlib import Path


def load(model, index, device, pitch, rate):
    import rvc_python

    base = Path(rvc_python.__file__).parent / "base_model"
    for asset in ("hubert_base.pt", "rmvpe.pt", "rmvpe.onnx"):
        if not (base / asset).is_file():
            raise FileNotFoundError(asset)
    from rvc_python.infer import RVCInference

    vc = RVCInference(device=device, model_path=model, index_path=index, version="v2")
    vc.set_params(
        f0method="rmvpe", f0up_key=int(pitch), index_rate=float(rate) if index else 0.0
    )
    return vc


def main():
    model, index, device, pitch, rate, source, target = sys.argv[1:]
    load(model, index, device, pitch, rate).infer_file(source, target)


if __name__ == "__main__":
    main()
