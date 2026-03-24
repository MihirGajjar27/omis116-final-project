import argparse
import json
import torch
from pathlib import Path
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer


def compile_model_to_onnx(artifacts_dir="../artifacts/train_run_mlx_v2/best_model", output_path="../artifacts/train_run_mlx_v2/best_model/model.onnx", opset=17):
    model_alias_to_hf = {
        "bge-small": "BAAI/bge-small-en-v1.5",
        "bge-base": "BAAI/bge-base-en-v1.5",
    }

    project_root = Path(__file__).resolve().parents[1]
    artifacts = Path(artifacts_dir)
    out_path = Path(output_path)
    if not artifacts.is_absolute():
        artifacts = project_root / artifacts
    if not out_path.is_absolute():
        out_path = project_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta_path = artifacts / "training_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    base_name = str(meta.get("base_student_model", "bge-small")).strip()
    hf_model_id = model_alias_to_hf.get(base_name, base_name)
    max_seq_length = int(meta.get("max_seq_length", 128))

    model = AutoModel.from_pretrained(hf_model_id)
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(artifacts), local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id)

    mlx_weights_path = artifacts / "model_weights.safetensors"
    if not mlx_weights_path.exists():
        raise FileNotFoundError(f"Missing fine-tuned weights: {mlx_weights_path}")

    def map_mlx_key_to_hf(key: str) -> str | None:
        if key.startswith("embeddings."):
            return (
                key.replace("embeddings.norm.", "embeddings.LayerNorm.")
                .replace("embeddings.word_embeddings.", "embeddings.word_embeddings.")
                .replace("embeddings.position_embeddings.", "embeddings.position_embeddings.")
                .replace("embeddings.token_type_embeddings.", "embeddings.token_type_embeddings.")
            )
        if key.startswith("encoder.layers."):
            key = key.replace("encoder.layers.", "encoder.layer.")
            key = key.replace(".attention.query_proj.", ".attention.self.query.")
            key = key.replace(".attention.key_proj.", ".attention.self.key.")
            key = key.replace(".attention.value_proj.", ".attention.self.value.")
            key = key.replace(".attention.out_proj.", ".attention.output.dense.")
            key = key.replace(".ln1.", ".attention.output.LayerNorm.")
            key = key.replace(".linear1.", ".intermediate.dense.")
            key = key.replace(".linear2.", ".output.dense.")
            key = key.replace(".ln2.", ".output.LayerNorm.")
            return key
        if key.startswith("pooler."):
            return key.replace("pooler.", "pooler.dense.")
        return None

    state = model.state_dict()
    mapped_count = 0
    skipped = []

    with safe_open(str(mlx_weights_path), framework="pt") as f:
        for mlx_key in f.keys():
            hf_key = map_mlx_key_to_hf(mlx_key)
            if hf_key is None or hf_key not in state:
                skipped.append(mlx_key)
                continue
            tensor = f.get_tensor(mlx_key)
            if state[hf_key].shape != tensor.shape:
                skipped.append(mlx_key)
                continue


            state[hf_key] = tensor.to(dtype=state[hf_key].dtype)
            mapped_count += 1

    model.load_state_dict(state, strict=False)
    model.eval()

    sample = tokenizer(
        "ONNX export sample text",
        return_tensors="pt",
        truncation=True,
        max_length=max_seq_length,
    )

    input_names = ["input_ids", "attention_mask"]
    args = (sample["input_ids"], sample["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "sequence"},
        "attention_mask": {0: "batch", 1: "sequence"},
        "last_hidden_state": {0: "batch", 1: "sequence"},
        "pooler_output": {0: "batch"},
    }

    if "token_type_ids" in sample:
        input_names.append("token_type_ids")
        args = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "sequence"}

    class ModelForOnnx(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            out = self.wrapped(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=True,
            )
            return out.last_hidden_state, out.pooler_output

    export_model = ModelForOnnx(model)

    try:
        torch.onnx.export(
            export_model,
            args,
            str(out_path),
            input_names=input_names,
            output_names=["last_hidden_state", "pooler_output"],
            opset_version=opset,
            dynamo=True,
            dynamic_axes=dynamic_axes,
        )
    except TypeError:
        torch.onnx.export(
            export_model,
            args,
            str(out_path),
            input_names=input_names,
            output_names=["last_hidden_state", "pooler_output"],
            opset_version=opset,
            dynamic_axes=dynamic_axes,
        )

    print(f"model path output: {out_path}")
    print(f"loaded the fine-tuned tensorf for mlx: {mapped_count}")
    if skipped:
        print(f"Skipped tensors need to debug: {len(skipped)}")
    return str(out_path)


def _main():
    parser = argparse.ArgumentParser(description="Compile trained artifact weights to ONNX")
    parser.add_argument("--artifacts-dir", default="artifacts/train_run_mlx_v2/best_model")
    parser.add_argument("--output-path", default="artifacts/train_run_mlx_v2/best_model/model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    compile_model_to_onnx(args.artifacts_dir, args.output_path, args.opset)


if __name__ == "__main__":
    _main()
