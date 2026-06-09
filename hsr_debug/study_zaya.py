# study_zaya.py
import os

# ⭐ 强制 Triton 后端，绕开 flashinfer
os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN_VLLM_V1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLING"] = "0"


from vllm import LLM, SamplingParams

llm = LLM(
    model="/root/autodl-tmp/zaya8B",
    dtype="bfloat16",
    gpu_memory_utilization=0.85,
    max_model_len=2048,
    enforce_eager=True,
    trust_remote_code=True,
    kernel_config={"moe_backend": "triton"},   # ⭐ 关键这一行
)

# 打印模型结构
try:
    model = llm.llm_engine.engine_core.model_executor.driver_worker.worker.model_runner.model
except AttributeError:
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

with open("zaya8b_arch.txt", "w") as f:
    f.write("=" * 80 + "\n")
    f.write(str(model) + "\n")
    f.write("=" * 80 + "\n")

print("✅ 已写入 zaya8b_arch.txt")

sampling_params = SamplingParams(temperature=0.7, max_tokens=512)
messages = [{"role": "user", "content": "Who are you?"}]
outputs = llm.chat(messages, sampling_params)
print("=" * 50)
print(outputs[0].outputs[0].text)