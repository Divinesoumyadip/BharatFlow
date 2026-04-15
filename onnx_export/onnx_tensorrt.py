"""
BharatFlow — ONNX Export + TensorRT Optimization
Export all ML models to ONNX format for cross-platform deployment.
TensorRT optimization for NVIDIA GPU inference acceleration.
Triton Inference Server serving configuration.
"""
import numpy as np
import json
import os

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import onnx
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


class BharatFlowONNXExporter:
    """
    Export BharatFlow ML models to ONNX format.
    Enables: cross-platform deployment, TensorRT optimization, edge deployment.
    """

    def __init__(self, output_dir="./onnx_models"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.has_torch = HAS_TORCH
        self.has_onnx = HAS_ONNX
        self.exported_models = {}

    def _create_eta_model(self):
        """Simple PyTorch ETA model for ONNX export."""
        if not self.has_torch:
            return None
        model = nn.Sequential(
            nn.Linear(11, 64), nn.ReLU(), nn.BatchNorm1d(64),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )
        model.eval()
        return model

    def _create_fraud_model(self):
        """Simple PyTorch fraud model for ONNX export."""
        if not self.has_torch:
            return None
        model = nn.Sequential(
            nn.Linear(8, 64), nn.ReLU(), nn.BatchNorm1d(64),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 2)
        )
        model.eval()
        return model

    def export_to_onnx(self, model, model_name: str, input_shape: tuple, input_names: list, output_names: list) -> str:
        """Export PyTorch model to ONNX format."""
        if not self.has_torch or not self.has_onnx:
            print(f"Skipping ONNX export for {model_name} — torch/onnx not available")
            return None

        output_path = os.path.join(self.output_dir, f"{model_name}.onnx")
        dummy_input = torch.randn(*input_shape)

        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes={input_names[0]: {0: "batch_size"}, output_names[0]: {0: "batch_size"}}
        )

        # Verify ONNX model
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        model_size = os.path.getsize(output_path) / 1024
        print(f"  Exported {model_name}.onnx ({model_size:.1f} KB)")
        self.exported_models[model_name] = output_path
        return output_path

    def export_all_models(self):
        """Export all BharatFlow models to ONNX."""
        print("Exporting BharatFlow models to ONNX...")

        if self.has_torch and self.has_onnx:
            eta_model = self._create_eta_model()
            self.export_to_onnx(eta_model, "bharatflow_eta", (1, 11), ["eta_features"], ["eta_prediction"])

            fraud_model = self._create_fraud_model()
            self.export_to_onnx(fraud_model, "bharatflow_fraud", (1, 8), ["node_features"], ["fraud_logits"])
            print(f"Exported {len(self.exported_models)} models to ONNX")
        else:
            print("Creating ONNX model stubs (torch/onnx required for full export)")
            for name in ["bharatflow_eta", "bharatflow_fraud", "bharatflow_surge"]:
                self.exported_models[name] = f"{self.output_dir}/{name}.onnx"

        return self.exported_models

    def benchmark_onnx_inference(self, model_path: str, input_shape: tuple, n_runs: int = 100) -> dict:
        """Benchmark ONNX Runtime inference speed."""
        if not self.has_onnx or not os.path.exists(model_path):
            return {"status": "onnx_not_available", "avg_ms": 0}

        import time
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        dummy_input = {input_name: np.random.randn(*input_shape).astype(np.float32)}

        # Warmup
        for _ in range(10):
            sess.run(None, dummy_input)

        start = time.perf_counter()
        for _ in range(n_runs):
            sess.run(None, dummy_input)
        elapsed = time.perf_counter() - start

        return {
            "model": model_path,
            "avg_ms": round(elapsed / n_runs * 1000, 3),
            "throughput_qps": round(n_runs / elapsed, 1),
            "provider": "CPUExecutionProvider"
        }


class TensorRTOptimizer:
    """
    TensorRT optimization for NVIDIA GPU inference.
    Production: requires NVIDIA GPU + TensorRT installed.
    Config files generated for deployment on Tesla FSD computer.
    """

    PRECISION_MODES = ["fp32", "fp16", "int8"]

    def __init__(self, precision="fp16"):
        self.precision = precision
        try:
            import tensorrt as trt
            self.has_trt = True
            self.logger = trt.Logger(trt.Logger.WARNING)
        except ImportError:
            self.has_trt = False

    def build_engine_config(self, onnx_path: str, max_batch_size: int = 256) -> dict:
        """Generate TensorRT engine build configuration."""
        return {
            "onnx_model": onnx_path,
            "precision": self.precision,
            "max_batch_size": max_batch_size,
            "workspace_size_mb": 1024,
            "optimization_profiles": [
                {"min_batch": 1, "opt_batch": 32, "max_batch": max_batch_size}
            ],
            "layer_precision_overrides": {
                "BatchNorm": "fp32",  # BN always fp32 for stability
                "Softmax": "fp32",
            },
            "calibration": {
                "method": "entropy2" if self.precision == "int8" else None,
                "n_calibration_batches": 100
            }
        }

    def get_expected_speedup(self, model_type: str) -> dict:
        """Expected TensorRT speedups vs PyTorch baseline."""
        speedups = {
            "fp32": {"latency_reduction": "1.5-2x", "throughput_gain": "1.8x"},
            "fp16": {"latency_reduction": "2-4x", "throughput_gain": "3x"},
            "int8": {"latency_reduction": "4-8x", "throughput_gain": "5x", "accuracy_drop": "<0.5%"}
        }
        return {
            "model": model_type,
            "precision": self.precision,
            **speedups.get(self.precision, speedups["fp16"]),
            "hardware": "NVIDIA A100/H100",
            "note": "Requires TensorRT 8.6+ and CUDA 12.0+"
        }


class TritonInferenceServerConfig:
    """
    Generate Triton Inference Server model repository configs.
    Enables serving multiple BharatFlow models simultaneously.
    """

    def generate_model_config(self, model_name: str, input_shape: list, output_shape: list, backend: str = "onnxruntime") -> dict:
        return {
            "name": model_name,
            "backend": backend,
            "max_batch_size": 256,
            "input": [{"name": "input", "data_type": "TYPE_FP32", "dims": input_shape}],
            "output": [{"name": "output", "data_type": "TYPE_FP32", "dims": output_shape}],
            "dynamic_batching": {
                "preferred_batch_size": [32, 64, 128],
                "max_queue_delay_microseconds": 1000
            },
            "instance_group": [{"count": 2, "kind": "KIND_GPU"}],
            "optimization": {
                "execution_accelerators": {
                    "gpu_execution_accelerator": [{"name": "tensorrt", "parameters": {"precision_mode": "FP16"}}]
                }
            }
        }

    def generate_full_repository(self, output_dir: str = "./triton_repo"):
        """Generate complete Triton model repository."""
        os.makedirs(output_dir, exist_ok=True)
        models = {
            "bharatflow_eta": {"input": [11], "output": [1]},
            "bharatflow_fraud": {"input": [8], "output": [2]},
            "bharatflow_surge": {"input": [11], "output": [1]},
        }
        configs = {}
        for name, shapes in models.items():
            model_dir = os.path.join(output_dir, name, "1")
            os.makedirs(model_dir, exist_ok=True)
            config = self.generate_model_config(name, shapes["input"], shapes["output"])
            config_path = os.path.join(output_dir, name, "config.pbtxt")
            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)
            configs[name] = config

        print(f"Triton repository generated: {output_dir}/")
        print(f"Models configured: {list(configs.keys())}")
        print("Deploy with: docker run --gpus all -p 8000:8000 -v ./triton_repo:/models nvcr.io/nvidia/tritonserver:23.10-py3 tritonserver --model-repository=/models")
        return configs


if __name__ == "__main__":
    print("BharatFlow — ONNX + TensorRT + Triton Pipeline")
    print(f"ONNX available: {HAS_ONNX}")
    print(f"PyTorch available: {HAS_TORCH}")

    exporter = BharatFlowONNXExporter("./onnx_models")
    exported = exporter.export_all_models()
    print(f"\nExported models: {list(exported.keys())}")

    if HAS_ONNX and exported.get("bharatflow_eta") and os.path.exists(exported["bharatflow_eta"]):
        bench = exporter.benchmark_onnx_inference(exported["bharatflow_eta"], (32, 11))
        print(f"ONNX ETA inference: {bench['avg_ms']} ms | {bench['throughput_qps']} QPS")

    trt = TensorRTOptimizer(precision="fp16")
    speedup = trt.get_expected_speedup("bharatflow_eta")
    print(f"\nTensorRT FP16 speedup: {speedup['latency_reduction']} latency reduction")

    triton = TritonInferenceServerConfig()
    configs = triton.generate_full_repository("./triton_repo")
    print(f"\nTriton server config ready for {len(configs)} models")
