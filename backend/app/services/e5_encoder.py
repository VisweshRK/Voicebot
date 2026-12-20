"""Offline multilingual E5 encoder using the locally downloaded ONNX model."""

from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[3] / ".models" / "e5"


class E5Encoder:
    def __init__(self, directory: Path = MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(directory / "onnx/model_quantized.onnx"),
                                            sess_options=options, providers=["CPUExecutionProvider"])

    def encode(self, texts: list[str]):
        import numpy as np

        encoded = self.tokenizer.encode_batch(texts)
        inputs = {"input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                  "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
                  "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64)}
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        mask = inputs["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
