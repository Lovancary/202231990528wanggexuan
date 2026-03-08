from __future__ import annotations


def main() -> int:
    import sys

    print("python:", sys.version.replace("\n", " "))

    try:
        import torch
        import torchvision

        print("torch:", torch.__version__)
        print("torchvision:", torchvision.__version__)
        print("cuda_available:", torch.cuda.is_available())
    except Exception as e:
        print("torch_import_error:", repr(e))

    try:
        import sklearn
        import matplotlib
        import PIL

        print("sklearn:", sklearn.__version__)
        print("matplotlib:", matplotlib.__version__)
        print("Pillow:", PIL.__version__)
    except Exception as e:
        print("misc_import_error:", repr(e))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

