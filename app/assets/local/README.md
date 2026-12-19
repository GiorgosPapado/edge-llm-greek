This folder is listed in pubspec.yaml so that `flutter build apk` works from a clean clone (the folder must exist).
Its content is gitignored: run `python tools/prepare_local_assets.py` to copy the int8 e5-small ONNX model and the
compact tokenizer here (about 123 MB) before building. Without them the app starts and shows an explicit
"embedder assets missing" error instead of answering.
