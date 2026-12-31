#!/usr/bin/env bash
# Sourced by both host launchers. Inspect the measured commit, never the
# installed package on the host, when choosing the files to verify.
select_native_files() {
  native_files=(vllm_gr/__init__.py vllm_gr/platforms/npu/__init__.py)
  if git -C "$PROJECT_DIR" cat-file -e "$git_sha:vllm_ascend_native" 2>/dev/null; then
    native_files+=(
      vllm_ascend_native/{__init__,platform,worker/model_runner,graph/manager}.py
      vllm_gr/platforms/npu/gr/{beam/runner,runner,worker}.py
    )
    log "Ascend backend: split (vllm_ascend_native)"
  else
    native_files+=(vllm_gr/platforms/npu/{model_runner,beam_runner,acl_graph,platform}.py)
    log "Ascend backend: integrated (vllm_gr)"
  fi
}

check_native_runtime() {
  native_exec python - "$MODEL_PATH" "$CATALOG" "$PROMPT" "$NPU_DEVICE_ID" <<'PY'
import os, sys
from pathlib import Path
from importlib.metadata import version
import torch, torch_npu, vllm_gr
from vllm.platforms import current_platform

root = Path.cwd().resolve()
if Path(vllm_gr.__file__).resolve() != root / "vllm_gr/__init__.py":
    raise RuntimeError(f"unexpected GR module {vllm_gr.__file__}")
if (root / "vllm_ascend_native").is_dir():
    import vllm_ascend_native
    if Path(vllm_ascend_native.__file__).resolve() != root / "vllm_ascend_native/__init__.py":
        raise RuntimeError(f"unexpected Ascend module {vllm_ascend_native.__file__}")
    from vllm_ascend_native.platform import AscendPlatform
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
else:
    from vllm_gr.platforms.npu.platform import AscendPlatform
    from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
if not isinstance(current_platform, AscendPlatform):
    raise RuntimeError(f"unexpected platform {type(current_platform)}")
if torch.npu.device_count() != 1 or os.environ["ASCEND_RT_VISIBLE_DEVICES"] != sys.argv[4]:
    raise RuntimeError("expected one visible NPU")
for name in sys.argv[1:4]:
    if not Path(name).exists():
        raise FileNotFoundError(name)
print("Native Ascend", torch.npu.get_device_name(0), vllm_gr.__file__,
      AscendPlatform.__module__, AscendBeamExecution.__module__,
      {p: version(p) for p in ("torch", "torch-npu", "vllm", "triton-ascend")})
PY
}
