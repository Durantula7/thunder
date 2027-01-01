"""swin_m 训练、评估、日志与特征缓存（B / M3，GPU 版本）。"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config as C
from . import data_prep as D
from . import losses as L
from . import metrics as M
from . import m3
from .swin_m import (
    SwinMConfig,
    SwinMoE2kmFull,
    build_swin_m,
    config_from_dict,
    swin_m_config,
)
from .utils import now_iso, read_json, set_seed, write_json

RELEASE_VERSION_DEFAULT = "202606-v2"
RELEASE_SUBDIR = "releases"


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
def release_results_dir(release_version: str = RELEASE_VERSION_DEFAULT) -> Path:
    return C.RESULTS_DIR / RELEASE_SUBDIR / release_version


def swin_work_root() -> Path:
    return C.PROCESSED_DIR / "swin_m_runs"


def feature_cache_path() -> Path:
    return swin_work_root() / "features_v2_27_fp16.npy"


def feature_cache_meta_path() -> Path:
    return swin_work_root() / "features_v2_27_meta.json"


def ensure_feature_cache(force: bool = False) -> Path:
    """构建 / 复用 27 通道特征缓存（float16，memmap，gitignored）。"""
    path = feature_cache_path()
    meta_path = feature_cache_meta_path()
    if path.exists() and meta_path.exists() and not force:
        meta = read_json(meta_path)
        if (
            meta.get("feature_set") == "v2_27"
            and meta.get("shape") == [C.ORIGIN_FRAMES, C.HISTORY_FRAMES, D.FEATURE_CHANNELS_V2, C.ROWS, C.COLS]
            and path.stat().st_size == int(np.prod(meta["shape"])) * 2
        ):
            return path
    swin_work_root().mkdir(parents=True, exist_ok=True)
    resources = D.make_resources("near")
    shape = (C.ORIGIN_FRAMES, C.HISTORY_FRAMES, D.FEATURE_CHANNELS_V2, C.ROWS, C.COLS)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    t0 = time.perf_counter()
    for t in range(C.ORIGIN_FRAMES):
        mm[t] = D.build_feature_sample(resources, t, feature_set="v2_27").astype(np.float16)
        if (t + 1) % 200 == 0 or t == C.ORIGIN_FRAMES - 1:
            print(f"[swin_m/cache] {t+1}/{C.ORIGIN_FRAMES} frames ({time.perf_counter()-t0:.1f}s)", flush=True)
    mm.flush()
    del mm
    meta = {
        "feature_set": "v2_27",
        "shape": list(shape),
        "dtype": "float16",
        "channels": list(D.FEATURE_NAMES_V2),
        "base_channels": list(D.FEATURE_NAMES_V1),
        "note": "v2 adds 3 causal features (max_abs_roll_6h, cum_10km_3h, trend_1h_vs_prev_1h); all from t-1 and earlier. Only cache float16, converted to float32 in loader.",
        "built_at": now_iso(),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "source": "raw CSV -> D.build_feature_sample(feature_set='v2_27')",
    }
    write_json(meta_path, meta)
    return path


class CachedSwinDataset(Dataset):
    """从 float16 特征 memmap 读取 27 通道样本。"""

    def __init__(self, feature_path: Path, labels: np.ndarray, frame_ids: Iterable[int]) -> None:
        self.feature_path = str(feature_path)
        self.labels = labels
        self.frame_ids = [int(x) for x in frame_ids]
        self._features = None

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _open(self):
        if self._features is None:
            self._features = np.load(self.feature_path, mmap_mode="r")
        return self._features

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.frame_ids[idx]
        x = np.asarray(self._open()[t], dtype=np.float32)
        y = np.asarray(self.labels[t], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y.copy())


class OnTheFlySwinDataset(Dataset):
    """训练用：在 worker/主进程内从 15 min 场实时构造 27 通道因果特征（避免每 epoch 读 11 GB 特征文件）。"""

    def __init__(self, product: str, frame_ids: Iterable[int], feature_set: str = "v2_27") -> None:
        self.product = product
        self.feature_set = feature_set
        self.frame_ids = [int(x) for x in frame_ids]
        self._res = None

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _open(self):
        if self._res is None:
            self._res = D.make_resources(self.product)
        return self._res

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.frame_ids[idx]
        res = self._open()
        x = D.build_feature_sample(res, t, feature_set=self.feature_set)
        y = np.asarray(res.labels[t], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y.copy())


class OnTheFlyAuxDataset(Dataset):
    """辅助头训练用：实时构造 27 通道特征，并读取次数/强度目标 memmap。"""

    def __init__(self, frame_ids: Iterable[int], n_path: Path, mi_path: Path, ml_path: Path) -> None:
        self.frame_ids = [int(x) for x in frame_ids]
        self.n_path, self.mi_path, self.ml_path = str(n_path), str(mi_path), str(ml_path)
        self._res = self._n = self._mi = self._ml = None

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _open(self):
        if self._res is None:
            self._res = D.make_resources("near")
            self._n = np.load(self.n_path, mmap_mode="r")
            self._mi = np.load(self.mi_path, mmap_mode="r")
            self._ml = np.load(self.ml_path, mmap_mode="r")

    def __getitem__(self, idx: int):
        t = self.frame_ids[idx]
        self._open()
        x = D.build_feature_sample(self._res, t, feature_set="v2_27")
        y = np.asarray(self._res.labels[t], dtype=np.float32)
        n = np.array(self._n[t], dtype=np.float32, copy=True)
        mi = np.array(self._mi[t], dtype=np.float32, copy=True)
        ml = np.array(self._ml[t], dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.from_numpy(y.copy()), torch.from_numpy(n), torch.from_numpy(mi), torch.from_numpy(ml)


class FeatureOnlyDataset(Dataset):
    """只读取 27 通道特征（推理/全量预测用），顶层类以支持 Windows spawn worker。"""

    def __init__(self, feature_path: Path, frame_ids: Iterable[int]) -> None:
        self.feature_path = str(feature_path)
        self.frame_ids = [int(x) for x in frame_ids]
        self._features = None

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _open(self):
        if self._features is None:
            self._features = np.load(self.feature_path, mmap_mode="r")
        return self._features

    def __getitem__(self, idx: int) -> torch.Tensor:
        t = self.frame_ids[idx]
        return torch.from_numpy(np.asarray(self._open()[t], dtype=np.float32))


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class SwinTrainSpec:
    product: str = "near"
    variant: str = "baseline"  # baseline|no_moe|focal|weighted_bce|tversky_bce|dice_bce|dfl_gamma|nb_gamma
    seed: int = 42
    epochs: int = 20
    max_steps_per_epoch: int = 0  # 0 = 全部 train
    batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum: int = 2
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    patience: int = 5
    moe_aux_weight: float = 0.01
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    pos_weight: float = 5.0
    tversky_alpha: float = 0.82
    tversky_beta: float = 0.18
    tversky_weight: float = 1.0
    dice_weight: float = 0.5
    device: str = "cuda"
    precision: str = "bf16"  # bf16 | fp16 | fp32
    num_workers: int = 4
    grad_checkpoint: bool = True
    dropout: float = 0.1
    drop_path: float = 0.1
    official: bool = False
    release_version: str = RELEASE_VERSION_DEFAULT
    train_limit: int = 0  # 只用于快速 smoke；正式训练必须为 0
    val_limit: int = 0
    test_limit: int = 0  # 只用于 smoke；正式训练必须为 0
    aux_prob_weight: float = 0.2
    aux_gamma_weight: float = 0.05
    aux_l1_weight: float = 0.02
    label: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return f"swin_m__{self.product}__{self.variant}__seed{self.seed}"

    @property
    def model_version(self) -> str:
        return f"{self.product}-{self.variant}-seed{self.seed}-swin_m"

    @property
    def is_aux_task(self) -> bool:
        return self.variant in ("dfl_gamma", "nb_gamma")


AUX_VARIANTS = ("dfl_gamma", "nb_gamma")
LOSS_VARIANTS = ("baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce")


def spec_to_dict(spec: SwinTrainSpec) -> dict[str, Any]:
    d = asdict(spec)
    d.pop("extra", None)
    return d


def build_swin_config_for_spec(spec: SwinTrainSpec) -> SwinMConfig:
    overrides: dict[str, Any] = dict(
        in_channels=D.FEATURE_CHANNELS_V2,
        dropout=float(spec.dropout),
        drop_path=float(spec.drop_path),
        grad_checkpoint=bool(spec.grad_checkpoint),
    )
    if spec.variant == "no_moe":
        overrides.update(name="swin_m_no_moe", use_moe=False, moe_blocks=((), (), (), ()))
    elif spec.variant in AUX_VARIANTS:
        overrides.update(name=f"swin_m_{spec.variant}", aux_task=spec.variant)
    return swin_m_config(**overrides)


# ---------------------------------------------------------------------------
# 训练辅助
# ---------------------------------------------------------------------------
def resolve_device(value: str) -> str:
    v = (value or "auto").strip().lower()
    if v == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if v.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 但 torch.cuda.is_available() 为 False，请先安装 CUDA PyTorch")
    if v not in ("cpu",) and not v.startswith("cuda"):
        raise ValueError(f"未知设备: {value}")
    return v


def device_info(device: str) -> dict[str, Any]:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(int(device.split(":")[1]) if ":" in device else 0)
        info.update(
            {
                "gpu_name": prop.name,
                "gpu_total_memory_mb": round(prop.total_memory / (1024 * 1024), 1),
                "gpu_capability": f"{prop.major}.{prop.minor}",
            }
        )
    return info


def _autocast(device: str, precision: str, enabled: bool = True):
    if not enabled or not device.startswith("cuda") or precision == "fp32":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _make_loader(
    feature_path: Path,
    labels: np.ndarray,
    frames: Sequence[int],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    ds = CachedSwinDataset(feature_path, labels, frames)
    gen = torch.Generator()
    gen.manual_seed(seed)
    kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(num_workers),
        pin_memory=False,
        drop_last=False,
        generator=gen if shuffle else None,
        persistent_workers=bool(num_workers and num_workers > 0),
    )
    if num_workers and num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


def _make_train_loader(
    product: str,
    frames: Sequence[int],
    *,
    batch_size: int,
    seed: int,
    num_workers: int,
) -> DataLoader:
    ds = OnTheFlySwinDataset(product, frames)
    gen = torch.Generator()
    gen.manual_seed(seed)
    kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=False,
        drop_last=False,
        generator=gen,
        persistent_workers=bool(num_workers and num_workers > 0),
    )
    if num_workers and num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


def _train_loss(spec: SwinTrainSpec, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if spec.variant == "focal":
        return L.focal_bce_with_logits(logits, y, spec.focal_gamma, spec.focal_alpha)
    if spec.variant == "weighted_bce":
        return L.weighted_bce_with_logits(logits, y, pos_weight=spec.pos_weight)
    if spec.variant == "tversky_bce":
        return L.tversky_bce_loss_with_logits(
            logits,
            y,
            alpha=spec.tversky_alpha,
            beta=spec.tversky_beta,
            pos_weight=spec.pos_weight,
            tversky_weight=spec.tversky_weight,
        )
    if spec.variant == "dice_bce":
        return L.dice_bce_loss_with_logits(logits, y, dice_weight=spec.dice_weight, pos_weight=None)
    return F.binary_cross_entropy_with_logits(logits, y)


@torch.no_grad()
def evaluate_raw_loss(
    model: SwinMoE2kmFull,
    feature_path: Path,
    labels: np.ndarray,
    frames: Sequence[int],
    *,
    device: str,
    precision: str,
    batch_size: int,
    num_workers: int,
) -> float:
    model.eval()
    loader = _make_loader(feature_path, labels, frames, batch_size=batch_size, shuffle=False, seed=0, num_workers=num_workers)
    total, count = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with _autocast(device, precision):
            logits, _aux = model(x)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="sum")
        total += float(loss.detach().cpu())
        count += int(y.numel())
    return total / max(1, count)


@torch.no_grad()
def predict_probs(
    model: SwinMoE2kmFull,
    feature_path: Path,
    frames: Sequence[int],
    *,
    device: str,
    batch_size: int = 4,
    num_workers: int = 2,
) -> np.ndarray:
    model.eval()
    # 推理统一使用 fp32，避免 bf16 推理与校准/发布概率不一致
    loader = DataLoader(
        FeatureOnlyDataset(feature_path, frames),
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=False,
        persistent_workers=False,
    )
    outs: list[np.ndarray] = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        logits, _aux = model(x)
        probs = torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32)
        outs.append(probs)
    if not outs:
        return np.empty((0, model.num_outputs, C.ROWS, C.COLS), dtype=np.float32)
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.no_grad()
def predict_to_memmap(
    model: SwinMoE2kmFull,
    feature_path: Path,
    out_path: Path,
    *,
    device: str,
    batch_size: int = 4,
    num_workers: int = 2,
) -> np.memmap:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32, shape=(C.ORIGIN_FRAMES, model.num_outputs, C.ROWS, C.COLS)
    )
    model.eval()
    loader = DataLoader(
        FeatureOnlyDataset(feature_path, range(C.ORIGIN_FRAMES)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=False,
        persistent_workers=False,
    )
    start = 0
    for x in loader:
        x = x.to(device, non_blocking=True)
        logits, _aux = model(x)
        probs = torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32)
        n = probs.shape[0]
        mm[start : start + n] = probs
        start += n
    mm.flush()
    return mm


# ---------------------------------------------------------------------------
# 主训练 + 评估
# ---------------------------------------------------------------------------
def train_and_evaluate(
    spec: SwinTrainSpec,
    split: dict[str, Any],
    *,
    feature_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    rdir = release_results_dir(spec.release_version)
    runs_out = rdir / ("ppt5_runs" if spec.is_aux_task else "runs")
    runs_out.mkdir(parents=True, exist_ok=True)
    summary_path = runs_out / f"{spec.run_id}.json"
    if summary_path.exists() and not force:
        return read_json(summary_path)

    run_dir = swin_work_root() / spec.run_id
    if run_dir.exists() and force:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(spec.device)
    spec = replace(spec, device=device)
    set_seed(spec.seed)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    cfg = build_swin_config_for_spec(spec)
    set_seed(spec.seed)
    model = build_swin_m(spec.product, cfg).to(device)

    train_frames = list(split["train"])
    val_frames = list(split["val"])
    test_frames = list(split["test"])
    if spec.train_limit:
        train_frames = train_frames[: spec.train_limit]
    if spec.val_limit:
        val_frames = val_frames[: spec.val_limit]
    if spec.test_limit and not spec.official:
        test_frames = test_frames[: spec.test_limit]
    resources = D.make_resources(spec.product)
    labels = resources.labels
    del resources

    train_loader = _make_train_loader(
        spec.product, train_frames, batch_size=spec.batch_size, seed=spec.seed, num_workers=spec.num_workers
    )
    steps_per_epoch = len(train_loader)
    if spec.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, spec.max_steps_per_epoch)
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / max(1, spec.grad_accum)))
    total_opt_steps = max(1, opt_steps_per_epoch * spec.epochs)
    warmup_steps = int(total_opt_steps * spec.warmup_frac) if spec.warmup_frac > 0 else 0
    opt_kwargs = dict(lr=spec.lr, weight_decay=spec.weight_decay)
    if device.startswith("cuda"):
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if (spec.precision == "fp16" and device.startswith("cuda")) else None

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    best_path = run_dir / "model_best.pt"
    last_path = run_dir / "model_last.pt"
    epochs_no_improve = 0
    resume_path = run_dir / "resume_state.pt"
    start_epoch = 1
    elapsed_prior = 0.0
    if resume_path.exists() and not force:
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        history = st.get("history", [])
        best_val = float(st.get("best_val", float("inf")))
        best_epoch = int(st.get("best_epoch", 0))
        epochs_no_improve = int(st.get("epochs_no_improve", 0))
        start_epoch = int(st.get("epoch", 0)) + 1
        elapsed_prior = float(st.get("elapsed", 0.0))
        print(f"[swin_m] resume {spec.run_id} from epoch {start_epoch} (best {best_epoch})", flush=True)
    t_start = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, spec.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running_t = None
        running_bce_t = None
        running_aux_t = None
        running_main_t = None
        counted = 0
        opt.zero_grad(set_to_none=True)
        pending = 0
        last_routing: dict[str, Any] | None = None
        data_time = 0.0
        loop_t0 = time.perf_counter()
        for step, (x, y) in enumerate(train_loader):
            if spec.max_steps_per_epoch and step >= spec.max_steps_per_epoch:
                break
            data_time += time.perf_counter() - loop_t0
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast(device, spec.precision):
                if spec.is_aux_task:
                    raise RuntimeError("辅助头训练请使用 train_aux_and_evaluate")
                logits, aux = model(x)
                bce = _train_loss(spec, logits, y)
                loss = bce + (spec.moe_aux_weight * aux if cfg.use_moe else 0.0)
                scaled_loss = loss / float(spec.grad_accum)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            pending += 1
            loss_d = loss.detach()
            bce_d = bce.detach()
            aux_d = aux.detach() if cfg.use_moe else loss.new_zeros(())
            running_t = loss_d if running_t is None else running_t + loss_d
            running_bce_t = bce_d if running_bce_t is None else running_bce_t + bce_d
            running_main_t = loss_d if running_main_t is None else running_main_t + loss_d
            running_aux_t = aux_d if running_aux_t is None else running_aux_t + aux_d
            counted += 1
            is_last = (step + 1) >= steps_per_epoch
            if pending >= spec.grad_accum or is_last:
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                pending = 0
            if step == steps_per_epoch - 1:
                last_routing = model.routing_summary() if cfg.use_moe else None
            loop_t0 = time.perf_counter()
        train_sec = time.perf_counter() - ep_t0
        val_loss = evaluate_raw_loss(
            model,
            feature_path,
            labels,
            val_frames,
            device=device,
            precision=spec.precision,
            batch_size=spec.eval_batch_size,
            num_workers=0,
        )
        improved = val_loss < best_val - 1e-7
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": cfg.to_dict(),
                    "num_outputs": model.num_outputs,
                    "product": spec.product,
                    "run_id": spec.run_id,
                    "model_version": spec.model_version,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                best_path,
            )
        else:
            epochs_no_improve += 1
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_config": cfg.to_dict(),
                "num_outputs": model.num_outputs,
                "product": spec.product,
                "run_id": spec.run_id,
                "model_version": spec.model_version,
                "epoch": epoch,
                "val_loss": val_loss,
            },
            last_path,
        )
        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.startswith("cuda") else None
        peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1) if device.startswith("cuda") else None
        entry = {
            "epoch": epoch,
            "steps": counted,
            "train_loss_mean": round(float(running_t.cpu()) / max(1, counted), 6) if running_t is not None else 0.0,
            "bce_loss_mean": round(float(running_bce_t.cpu()) / max(1, counted), 6) if running_bce_t is not None else 0.0,
            "aux_loss_mean": round(float(running_aux_t.cpu()) / max(1, counted), 6) if (cfg.use_moe and running_aux_t is not None) else 0.0,
            "val_bce_loss": round(float(val_loss), 8),
            "is_best": bool(improved),
            "lr_end": round(float(sched.get_last_lr()[0]), 8),
            "epoch_seconds": round(train_sec, 3),
            "data_wait_seconds_approx": round(data_time, 3),
            "gpu_peak_allocated_mb": peak_alloc,
            "gpu_peak_reserved_mb": peak_res,
            "routing": last_routing,
        }
        history.append(entry)
        print(
            f"[swin_m] {spec.run_id} epoch {epoch}/{spec.epochs} "
            f"loss={entry['train_loss_mean']:.4f} bce={entry['bce_loss_mean']:.4f} "
            f"val_bce={val_loss:.6f} best={best_epoch} {train_sec:.1f}s",
            flush=True,
        )
        write_json(run_dir / "training_log.json", {"history": history})
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "elapsed": elapsed_prior + (time.perf_counter() - t_start),
            },
            resume_path,
        )
        if epochs_no_improve >= spec.patience:
            print(f"[swin_m] early stop at epoch {epoch} (best {best_epoch})", flush=True)
            break

    train_seconds = round(elapsed_prior + (time.perf_counter() - t_start), 3)
    resume_path.unlink(missing_ok=True)
    # 重新加载最佳 checkpoint
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    # 保存最终使用的 model.pt（最佳权重），清理临时 checkpoint 以节省磁盘
    shutil.copy2(best_path, run_dir / "model.pt")
    for _tmp in (best_path, last_path):
        _tmp.unlink(missing_ok=True)

    # 1) 验证集预测 + val-only 校准/阈值
    t_val = time.perf_counter()
    val_raw = predict_probs(model, feature_path, val_frames, device=device, batch_size=spec.eval_batch_size, num_workers=0)
    val_seconds = time.perf_counter() - t_val
    val_labels = np.asarray(labels[val_frames], dtype=np.uint8)
    calibrators, thresholds, calib_summary = m3.fit_calibrators_and_thresholds(
        val_raw, val_labels, product=spec.product, seed=spec.seed
    )
    import joblib

    joblib.dump(
        {"calibrators": calibrators, "thresholds": thresholds, "methods": [c.method for c in calibrators]},
        run_dir / "calibration.joblib",
    )
    write_json(run_dir / "calibration.json", calib_summary)
    val_items = m3.evaluate_frames(
        val_raw, val_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="val"
    )

    # 2) 冻结（在访问 test 之前）
    split_path = C.RESULTS_DIR / "split.json"
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest() if split_path.exists() else None
    freeze = {
        "run_id": spec.run_id,
        "product": spec.product,
        "variant": spec.variant,
        "seed": spec.seed,
        "model_version": spec.model_version,
        "model_config": cfg.to_dict(),
        "parameter_count": model.parameter_count(),
        "split_hash": split_hash,
        "split_counts": split["counts"],
        "thresholds": [round(float(t), 6) for t in thresholds],
        "calibration_methods": [c.method for c in calibrators],
        "calibration_summary": calib_summary,
        "best_epoch": best_epoch,
        "best_val_bce": round(float(best_val), 8),
        "frozen_at": now_iso(),
        "note": "test 冻结文件在访问 test 标签/概率前写入；之后禁止用 test 修改模型、校准器或阈值。",
    }
    write_json(run_dir / "test_freeze.json", freeze)

    # 3) 冻结后推理
    train_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []
    raw_probs_path_str: str | None = None
    inference_ms = 0.0
    if spec.official:
        raw_probs_path = run_dir / "raw_probs.npy"
        t_full = time.perf_counter()
        full_raw = predict_to_memmap(
            model, feature_path, raw_probs_path, device=device, batch_size=spec.eval_batch_size, num_workers=0
        )
        inference_ms = round((time.perf_counter() - t_full) / C.ORIGIN_FRAMES * 1000.0, 3)
        # 用全量概率切片重算 val（与冻结前 val_raw 同一模型、确定性 fp32 推理）
        val_raw_eval = np.asarray(full_raw[val_frames], dtype=np.float32)
        val_labels_eval = np.asarray(labels[val_frames], dtype=np.uint8)
        val_items = m3.evaluate_frames(
            val_raw_eval, val_labels_eval, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="val"
        )
        test_raw_eval = np.asarray(full_raw[test_frames], dtype=np.float32)
        test_labels = np.asarray(labels[test_frames], dtype=np.uint8)
        test_items = m3.evaluate_frames(
            test_raw_eval, test_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="test"
        )
        train_raw_eval = np.asarray(full_raw[train_frames], dtype=np.float32)
        train_labels = np.asarray(labels[train_frames], dtype=np.uint8)
        train_items = m3.evaluate_frames(
            train_raw_eval,
            train_labels,
            calibrators,
            thresholds,
            product=spec.product,
            model_version=spec.model_version,
            split_name="train",
        )
        del full_raw
        raw_probs_path_str = str(raw_probs_path)
    else:
        t_test = time.perf_counter()
        test_raw = predict_probs(model, feature_path, test_frames, device=device, batch_size=spec.eval_batch_size, num_workers=0)
        test_seconds = time.perf_counter() - t_test
        inference_ms = round((val_seconds / max(1, len(val_frames)) + test_seconds / max(1, len(test_frames))) * 1000.0 / 2, 3)
        test_labels = np.asarray(labels[test_frames], dtype=np.uint8)
        test_items = m3.evaluate_frames(
            test_raw, test_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="test"
        )
        np.save(run_dir / "val_raw.npy", val_raw.astype(np.float32))
        np.save(run_dir / "test_raw.npy", test_raw.astype(np.float32))

    write_json(
        run_dir / "test_access_log.json",
        {
            "run_id": spec.run_id,
            "accessed_at": now_iso(),
            "test_frames": len(test_frames),
            "access_purpose": "仅最终报告；冻结前未读取 test 标签或概率计算指标",
            "after_freeze": True,
        },
    )
    if device.startswith("cuda"):
        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    else:
        peak_alloc = peak_res = None
    config_payload = {
        "spec": spec_to_dict(spec),
        "model_config": cfg.to_dict(),
        "parameter_count": model.parameter_count(),
        "device_info": device_info(device),
        "train_frames": train_frames if not spec.train_limit else f"{len(train_frames)} (limited)",
        "val_frames": len(val_frames),
        "test_frames": len(test_frames),
        "feature_set": "v2_27",
        "feature_cache": str(feature_path),
        "train_seconds": train_seconds,
        "inference_ms_per_frame": inference_ms,
        "peak_gpu_allocated_mb": peak_alloc,
        "peak_gpu_reserved_mb": peak_res,
        "best_epoch": best_epoch,
        "best_val_bce": round(float(best_val), 8),
        "history": history,
    }
    write_json(run_dir / "config.json", config_payload)
    write_json(run_dir / "training_log.json", {"history": history})
    all_items = val_items + test_items + train_items
    summary: dict[str, Any] = {
        "run_id": spec.run_id,
        "product": spec.product,
        "variant": spec.variant,
        "changed_variable": {
            "baseline": "无（完整 swin_m 主基线）",
            "no_moe": "去掉局部 MoE（3 个 MoE FFN 改 dense FFN）",
            "focal": "损失由 BCE 改为 Focal（γ=2，α=0.25）",
            "weighted_bce": "损失由普通 BCE 改为加权 BCE（pos_weight=5）",
            "tversky_bce": "损失由普通 BCE 改为 Tversky+加权 BCE（α=0.82，β=0.18，pos_weight=5）",
            "dice_bce": "损失由 BCE 改为 BCE+0.5×Dice 辅助项",
            "dfl_gamma": "次数/强度辅助头：DFL 次数 + Gamma 强度",
            "nb_gamma": "次数/强度辅助头：NB 次数 + Gamma 强度",
        }.get(spec.variant, spec.variant),
        "seed": spec.seed,
        "official": bool(spec.official),
        "model_version": spec.model_version,
        "model_preset": cfg.name,
        "model_config": cfg.to_dict(),
        "device": device,
        "device_info": device_info(device),
        "precision": spec.precision,
        "num_workers": spec.num_workers,
        "grad_checkpoint": spec.grad_checkpoint,
        "epochs_configured": spec.epochs,
        "epochs_run": len(history),
        "batch_size": spec.batch_size,
        "grad_accum": spec.grad_accum,
        "effective_batch_size": spec.batch_size * spec.grad_accum,
        "learning_rate": spec.lr,
        "weight_decay": spec.weight_decay,
        "dropout": spec.dropout,
        "drop_path": spec.drop_path,
        "moe_aux_weight": spec.moe_aux_weight if cfg.use_moe else 0.0,
        "focal_gamma": spec.focal_gamma if spec.variant == "focal" else None,
        "focal_alpha": spec.focal_alpha if spec.variant == "focal" else None,
        "loss_params": {
            "variant": spec.variant,
            "pos_weight": spec.pos_weight if spec.variant in ("weighted_bce", "tversky_bce") else None,
            "tversky_alpha": spec.tversky_alpha if spec.variant == "tversky_bce" else None,
            "tversky_beta": spec.tversky_beta if spec.variant == "tversky_bce" else None,
            "tversky_weight": spec.tversky_weight if spec.variant == "tversky_bce" else None,
            "dice_weight": spec.dice_weight if spec.variant == "dice_bce" else None,
        },
        "parameter_count": model.parameter_count(),
        "moe_layer_count": model.moe_layer_count,
        "train_seconds": train_seconds,
        "inference_ms_per_frame": inference_ms,
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": len(history) * opt_steps_per_epoch,
        "opt_steps_per_epoch": opt_steps_per_epoch,
        "best_epoch": best_epoch,
        "best_val_bce": round(float(best_val), 8),
        "peak_gpu_allocated_mb": peak_alloc,
        "peak_gpu_reserved_mb": peak_res,
        "history": history,
        "thresholds": [round(float(t), 6) for t in thresholds],
        "calibration_methods": [c.method for c in calibrators],
        "calibration_comparison": calib_summary,
        "val_macro": m3.macro_average(val_items, "val"),
        "test_macro": m3.macro_average(test_items, "test"),
        "train_macro": m3.macro_average(train_items, "train") if train_items else None,
        "metrics": all_items,
        "raw_probs_path": raw_probs_path_str,
        "test_freeze_path": str(run_dir / "test_freeze.json"),
        "run_dir": str(run_dir),
        "generated_at": now_iso(),
    }
    write_json(summary_path, summary)
    if spec.official:
        official_path = rdir / "official_runs.json"
        official = read_json(official_path) if official_path.exists() else {}
        official[spec.product] = {
            "run_id": spec.run_id,
            "model_version": spec.model_version,
            "variant": spec.variant,
            "seed": spec.seed,
            "raw_probs_path": raw_probs_path_str,
            "run_dir": str(run_dir),
            "thresholds": summary["thresholds"],
            "calibration_methods": summary["calibration_methods"],
            "parameter_count": summary["parameter_count"],
            "model_config": cfg.to_dict(),
        }
        write_json(official_path, official)
    del model, opt, train_loader
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    return summary


# ---------------------------------------------------------------------------
# 套件默认 specs
# ---------------------------------------------------------------------------
def all_specs(
    *,
    epochs: int = 20,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 5e-4,
    seeds: Sequence[int] = (42, 2026),
    device: str = "cuda",
    precision: str = "bf16",
    num_workers: int = 4,
    grad_checkpoint: bool = True,
    release_version: str = RELEASE_VERSION_DEFAULT,
    max_steps_per_epoch: int = 0,
    patience: int = 5,
) -> list[SwinTrainSpec]:
    specs: list[SwinTrainSpec] = []
    common = dict(
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        device=device,
        precision=precision,
        num_workers=num_workers,
        grad_checkpoint=grad_checkpoint,
        release_version=release_version,
        max_steps_per_epoch=max_steps_per_epoch,
        patience=patience,
    )
    # near：6 个概率头变体 × 2 种子（官方 baseline 为 seed42）
    for variant in LOSS_VARIANTS:
        for seed in seeds:
            specs.append(
                SwinTrainSpec(
                    product="near",
                    variant=variant,
                    seed=seed,
                    official=(variant == "baseline" and seed == seeds[0]),
                    **common,
                )
            )
    # h3x8 / h1x24：baseline × 2 种子（官方为 seed42）
    for product in ("h3x8", "h1x24"):
        for seed in seeds:
            specs.append(
                SwinTrainSpec(
                    product=product,
                    variant="baseline",
                    seed=seed,
                    official=(seed == seeds[0]),
                    **common,
                )
            )
    return specs


def aux_specs(
    *,
    epochs: int = 20,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 5e-4,
    seeds: Sequence[int] = (42, 2026),
    device: str = "cuda",
    precision: str = "bf16",
    num_workers: int = 4,
    grad_checkpoint: bool = True,
    release_version: str = RELEASE_VERSION_DEFAULT,
    max_steps_per_epoch: int = 0,
    patience: int = 5,
) -> list[SwinTrainSpec]:
    return [
        SwinTrainSpec(
            product="near",
            variant=variant,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr=lr,
            device=device,
            precision=precision,
            num_workers=num_workers,
            grad_checkpoint=grad_checkpoint,
            release_version=release_version,
            max_steps_per_epoch=max_steps_per_epoch,
            patience=patience,
        )
        for variant in AUX_VARIANTS
        for seed in seeds
    ]


# ---------------------------------------------------------------------------
# 次数 / 强度辅助头（DFL vs NB + Gamma），完整 swin_m + 27 通道
# ---------------------------------------------------------------------------
def aux_cache_paths() -> dict[str, Path]:
    root = swin_work_root()
    return {
        "n": root / "aux_near_n_int32.npy",
        "mi": root / "aux_near_mean_i_float32.npy",
        "ml": root / "aux_near_mean_log_float32.npy",
        "dfl": root / "aux_near_dfl_meta.json",
    }


def ensure_aux_target_cache(force: bool = False) -> dict[str, Any]:
    """从原始 CSV 计数/强度场构造 near 两个头的次数与强度目标缓存。"""
    from . import ppt5_aux as A

    paths = aux_cache_paths()
    shape = (C.ORIGIN_FRAMES, 2, C.ROWS, C.COLS)
    if not force and all(paths[k].exists() for k in ("n", "mi", "ml")) and paths["dfl"].exists():
        meta = read_json(paths["dfl"])
        if meta.get("shape") == list(shape):
            return meta
    swin_work_root().mkdir(parents=True, exist_ok=True)
    targets = A.NearTargets()
    n_mm = np.lib.format.open_memmap(paths["n"], mode="w+", dtype=np.int32, shape=shape)
    mi_mm = np.lib.format.open_memmap(paths["mi"], mode="w+", dtype=np.float32, shape=shape)
    ml_mm = np.lib.format.open_memmap(paths["ml"], mode="w+", dtype=np.float32, shape=shape)
    for t in range(C.ORIGIN_FRAMES):
        n, mi, ml = targets.stats_for(t)
        n_mm[t] = n.astype(np.int32)
        mi_mm[t] = mi.astype(np.float32)
        ml_mm[t] = ml.astype(np.float32)
        if (t + 1) % 300 == 0 or t == C.ORIGIN_FRAMES - 1:
            print(f"[swin_m/aux-cache] {t+1}/{C.ORIGIN_FRAMES}", flush=True)
    n_mm.flush(); mi_mm.flush(); ml_mm.flush()
    split = D.get_split()
    train_counts = targets.train_counts_flat(split["train"])
    edges = L.make_dfl_edges()
    bin_info = L.compute_dfl_centers(train_counts, edges)
    meta = {
        "shape": list(shape),
        "fit_split": "train",
        "edges": edges.tolist(),
        "centers": bin_info["centers"].tolist(),
        "fallback_centers": bin_info["fallback_centers"].tolist(),
        "bin_train_counts": [int(v) for v in bin_info["bin_train_counts"]],
        "empty_bins": int(bin_info["empty_bins"]),
        "max_train_value": float(bin_info["max_train_value"]),
        "clipped_fraction": float(bin_info["clipped_fraction"]),
        "max_edge": float(edges[-1]),
        "n_bins": int(len(edges) - 1),
        "max_train_count": int(train_counts.max()),
        "frac_n_ge_1": round(float((train_counts >= 1).mean()), 6),
        "frac_n_ge_2": round(float((train_counts >= 2).mean()), 6),
        "built_at": now_iso(),
    }
    write_json(paths["dfl"], meta)
    del n_mm, mi_mm, ml_mm, targets
    gc.collect()
    return meta


class CachedAuxDataset(Dataset):
    def __init__(
        self,
        feature_path: Path,
        labels: np.ndarray,
        n_path: Path,
        mi_path: Path,
        ml_path: Path,
        frame_ids: Iterable[int],
    ) -> None:
        self.feature_path = str(feature_path)
        self.labels = labels
        self.n_path, self.mi_path, self.ml_path = str(n_path), str(mi_path), str(ml_path)
        self.frame_ids = [int(x) for x in frame_ids]
        self._f = self._n = self._mi = self._ml = None

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _open(self):
        if self._f is None:
            self._f = np.load(self.feature_path, mmap_mode="r")
            self._n = np.load(self.n_path, mmap_mode="r")
            self._mi = np.load(self.mi_path, mmap_mode="r")
            self._ml = np.load(self.ml_path, mmap_mode="r")

    def __getitem__(self, idx: int):
        t = self.frame_ids[idx]
        self._open()
        x = np.asarray(self._f[t], dtype=np.float32)
        y = np.asarray(self.labels[t], dtype=np.float32)
        n = np.array(self._n[t], dtype=np.float32, copy=True)
        mi = np.array(self._mi[t], dtype=np.float32, copy=True)
        ml = np.array(self._ml[t], dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.from_numpy(y.copy()), torch.from_numpy(n), torch.from_numpy(mi), torch.from_numpy(ml)


def _aux_loader(
    feature_path: Path,
    labels: np.ndarray,
    n_path: Path,
    mi_path: Path,
    ml_path: Path,
    frames: Sequence[int],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    ds = CachedAuxDataset(feature_path, labels, n_path, mi_path, ml_path, frames)
    gen = torch.Generator()
    gen.manual_seed(seed)
    kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(num_workers),
        pin_memory=False,
        drop_last=False,
        generator=gen if shuffle else None,
        persistent_workers=bool(num_workers and num_workers > 0),
    )
    if num_workers and num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


@torch.no_grad()
def evaluate_aux_loss_cached(
    model: SwinMoE2kmFull,
    feature_path: Path,
    labels: np.ndarray,
    n_path: Path,
    mi_path: Path,
    ml_path: Path,
    frames: Sequence[int],
    *,
    variant: str,
    edges: np.ndarray,
    centers: np.ndarray,
    count_weight: float,
    gamma_weight: float,
    gamma_aux_weight: float,
    device: str,
    precision: str,
    batch_size: int,
    num_workers: int,
) -> dict[str, float]:
    from .ppt5_aux import aux_loss_terms

    model.eval()
    loader = _aux_loader(feature_path, labels, n_path, mi_path, ml_path, frames, batch_size=batch_size, shuffle=False, seed=0, num_workers=num_workers)
    totals = {"prob_bce": 0.0, "count_loss": 0.0, "gamma_nll": 0.0, "gamma_l1": 0.0}
    n = 0
    for x, y, counts, mi, ml in loader:
        x = x.to(device, non_blocking=True); y = y.to(device); counts = counts.to(device); mi = mi.to(device); ml = ml.to(device)
        with _autocast(device, precision):
            logits, _moe_aux, aux_out = model.forward_with_aux(x)
            prob_loss = F.binary_cross_entropy_with_logits(logits.float(), y.float())
            count_loss, gamma_nll, gamma_l1 = aux_loss_terms(variant, aux_out, counts, mi, ml, edges)
        totals["prob_bce"] += float(prob_loss.detach().cpu())
        totals["count_loss"] += float(count_loss.detach().cpu())
        totals["gamma_nll"] += float(gamma_nll.detach().cpu())
        totals["gamma_l1"] += float(gamma_l1.detach().cpu())
        n += 1
    out = {k: v / max(1, n) for k, v in totals.items()}
    out["total"] = out["prob_bce"] + count_weight * out["count_loss"] + gamma_weight * out["gamma_nll"] + gamma_aux_weight * out["gamma_l1"]
    return {k: round(float(v), 8) for k, v in out.items()}


@torch.no_grad()
def evaluate_aux_metrics_cached(
    model: SwinMoE2kmFull,
    feature_path: Path,
    labels: np.ndarray,
    n_path: Path,
    mi_path: Path,
    ml_path: Path,
    frames: Sequence[int],
    *,
    variant: str,
    edges: np.ndarray,
    centers: np.ndarray,
    device: str,
    batch_size: int = 4,
    num_workers: int = 2,
) -> dict[str, Any]:
    model.eval()
    loader = _aux_loader(feature_path, labels, n_path, mi_path, ml_path, frames, batch_size=batch_size, shuffle=False, seed=0, num_workers=num_workers)
    count_nll_sum = gamma_nll_sum = count_abs_sum = intensity_abs_sum = prob_bce_sum = 0.0
    n_cells = n_nonzero = n_batches = 0
    for x, y, counts, mi, ml in loader:
        x = x.to(device); y = y.to(device).float(); counts = counts.to(device).float(); mi = mi.to(device); ml = ml.to(device)
        logits, _moe_aux, aux_out = model.forward_with_aux(x)
        prob_bce_sum += float(F.binary_cross_entropy_with_logits(logits.float(), y).cpu())
        n_batches += 1
        if variant == "dfl_gamma":
            bin_logits = aux_out[:, :, :33].permute(0, 1, 3, 4, 2)
            count_nll_sum += float(L.dfl_loss_from_logits(bin_logits, counts, edges).cpu()) * counts.numel()
            pred_count = L.dfl_expected_count(bin_logits, centers)
            gamma_mu_logits = aux_out[:, :, 33]
            gamma_k_logits = aux_out[:, :, 34]
        else:
            mu_logits = aux_out[:, :, 0]
            alpha_logits = aux_out[:, :, 1]
            mu = F.softplus(mu_logits) + 1e-6
            alpha = F.softplus(alpha_logits) + 1e-4
            count_nll_sum += float(L.nb_nll_with_params(counts, mu, alpha).sum().cpu())
            pred_count = mu
            gamma_mu_logits = aux_out[:, :, 2]
            gamma_k_logits = aux_out[:, :, 3]
        mu_i = F.softplus(gamma_mu_logits) + 1e-4
        k = F.softplus(gamma_k_logits) + 1e-4
        gamma_per_cell = L.gamma_nll_sufficient(counts, mi, ml, mu_i, k)
        mask = counts > 0
        gamma_nll_sum += float(gamma_per_cell.sum().cpu())
        n_nonzero += int(mask.sum().cpu())
        count_abs_sum += float((pred_count - counts).abs().sum().cpu())
        n_cells += int(counts.numel())
        intensity_abs_sum += float((mu_i[mask] - mi[mask]).abs().sum().cpu())
    frames_n = len(frames)
    return {
        "frames": int(frames_n),
        "cells": int(n_cells),
        "nonzero_cells": int(n_nonzero),
        "prob_bce_mean": round(prob_bce_sum / max(1, n_batches), 6),
        "count_nll": round(count_nll_sum / max(1, n_cells), 6),
        "count_mae": round(count_abs_sum / max(1, n_cells), 6),
        "gamma_nll": round(gamma_nll_sum / max(1, n_nonzero), 6),
        "intensity_mae": round(intensity_abs_sum / max(1, n_nonzero), 6),
    }


def train_aux_and_evaluate(
    spec: SwinTrainSpec,
    split: dict[str, Any],
    *,
    feature_path: Path,
    dfl_meta: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    from .ppt5_aux import aux_loss_terms

    if spec.variant not in AUX_VARIANTS:
        raise ValueError("train_aux_and_evaluate 仅支持 dfl_gamma / nb_gamma")
    rdir = release_results_dir(spec.release_version)
    runs_out = rdir / "ppt5_runs"
    runs_out.mkdir(parents=True, exist_ok=True)
    summary_path = runs_out / f"{spec.run_id}.json"
    if summary_path.exists() and not force:
        return read_json(summary_path)
    run_dir = swin_work_root() / spec.run_id
    if run_dir.exists() and force:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(spec.device)
    spec = replace(spec, device=device)
    set_seed(spec.seed)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    cfg = build_swin_config_for_spec(spec)
    set_seed(spec.seed)
    model = build_swin_m("near", cfg).to(device)
    train_frames = list(split["train"]); val_frames = list(split["val"]); test_frames = list(split["test"])
    if spec.train_limit:
        train_frames = train_frames[: spec.train_limit]
    if spec.val_limit:
        val_frames = val_frames[: spec.val_limit]
    if spec.test_limit:
        test_frames = test_frames[: spec.test_limit]
    resources = D.make_resources("near")
    labels = resources.labels
    del resources
    paths = aux_cache_paths()
    n_path, mi_path, ml_path = paths["n"], paths["mi"], paths["ml"]
    edges = np.asarray(dfl_meta["edges"], dtype=np.float64)
    centers = np.asarray(dfl_meta["centers"], dtype=np.float64)

    _aux_ds = OnTheFlyAuxDataset(train_frames, n_path, mi_path, ml_path)
    _aux_gen = torch.Generator(); _aux_gen.manual_seed(spec.seed)
    _aux_kwargs: dict[str, Any] = dict(
        batch_size=spec.batch_size, shuffle=True, num_workers=int(spec.num_workers),
        pin_memory=False, drop_last=False, generator=_aux_gen,
    )
    if spec.num_workers and spec.num_workers > 0:
        _aux_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(_aux_ds, **_aux_kwargs)
    steps_per_epoch = len(train_loader)
    if spec.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, spec.max_steps_per_epoch)
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / max(1, spec.grad_accum)))
    total_opt_steps = max(1, opt_steps_per_epoch * spec.epochs)
    warmup_steps = int(total_opt_steps * spec.warmup_frac) if spec.warmup_frac > 0 else 0
    opt_kwargs = dict(lr=spec.lr, weight_decay=spec.weight_decay)
    if device.startswith("cuda"):
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if (spec.precision == "fp16" and device.startswith("cuda")) else None
    history: list[dict[str, Any]] = []
    best_val = float("inf"); best_epoch = 0; epochs_no_improve = 0
    best_path = run_dir / "model_best.pt"; last_path = run_dir / "model_last.pt"
    t_start = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, spec.epochs + 1):
        model.train(); ep_t0 = time.perf_counter()
        sums_t = {k: None for k in ("loss", "prob", "count", "gamma", "l1", "moe")}; counted = 0
        opt.zero_grad(set_to_none=True); pending = 0; last_routing = None
        for step, (x, y, counts, mi, ml) in enumerate(train_loader):
            if spec.max_steps_per_epoch and step >= spec.max_steps_per_epoch:
                break
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True).float(); counts = counts.to(device, non_blocking=True).float(); mi = mi.to(device, non_blocking=True); ml = ml.to(device, non_blocking=True)
            with _autocast(device, spec.precision):
                logits, moe_aux, aux_out = model.forward_with_aux(x)
                prob_loss = F.binary_cross_entropy_with_logits(logits, y)
                count_loss, gamma_nll, gamma_l1 = aux_loss_terms(spec.variant, aux_out, counts, mi, ml, edges)
                # prob 权重为 1；count/gamma/l1 权重与 PPT5 旧实验一致（0.2/0.05/0.02）
                loss = prob_loss + 0.2 * count_loss + 0.05 * gamma_nll + 0.02 * gamma_l1 + spec.moe_aux_weight * moe_aux
                scaled_loss = loss / float(spec.grad_accum)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            pending += 1; counted += 1
            for _k, _v in (("loss", loss), ("prob", prob_loss), ("count", count_loss), ("gamma", gamma_nll), ("l1", gamma_l1), ("moe", moe_aux)):
                _d = _v.detach()
                sums_t[_k] = _d if sums_t[_k] is None else sums_t[_k] + _d
            is_last = (step + 1) >= steps_per_epoch
            if pending >= spec.grad_accum or is_last:
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                if scaler is not None:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True); sched.step(); pending = 0
            if step == steps_per_epoch - 1:
                last_routing = model.routing_summary()
        train_sec = time.perf_counter() - ep_t0
        val_losses = evaluate_aux_loss_cached(
            model, feature_path, labels, n_path, mi_path, ml_path, val_frames,
            variant=spec.variant, edges=edges, centers=centers,
            count_weight=0.2, gamma_weight=0.05, gamma_aux_weight=0.02,
            device=device, precision=spec.precision, batch_size=spec.eval_batch_size, num_workers=0,
        )
        val_total = float(val_losses["total"])
        improved = val_total < best_val - 1e-7
        if improved:
            best_val = val_total; best_epoch = epoch; epochs_no_improve = 0
            torch.save({"state_dict": model.state_dict(), "model_config": cfg.to_dict(), "num_outputs": model.num_outputs, "product": "near", "run_id": spec.run_id, "epoch": epoch, "val_total": val_total}, best_path)
        else:
            epochs_no_improve += 1
        torch.save({"state_dict": model.state_dict(), "model_config": cfg.to_dict(), "num_outputs": model.num_outputs, "product": "near", "run_id": spec.run_id, "epoch": epoch, "val_total": val_total}, last_path)
        _means = {_k: (round(float(_v.cpu()) / max(1, counted), 6) if _v is not None else 0.0) for _k, _v in sums_t.items()}
        entry = {"epoch": epoch, "steps": counted, "train_loss_mean": _means["loss"], "prob_bce_mean": _means["prob"], "count_loss_mean": _means["count"], "gamma_nll_mean": _means["gamma"], "gamma_l1_mean": _means["l1"], "moe_aux_mean": _means["moe"], "val_losses": val_losses, "val_total": val_total, "is_best": bool(improved), "epoch_seconds": round(train_sec, 3), "routing": last_routing}
        history.append(entry)
        print(f"[swin_m/aux] {spec.run_id} epoch {epoch}/{spec.epochs} loss={entry['train_loss_mean']:.4f} val_total={val_total:.4f} best={best_epoch} {train_sec:.1f}s", flush=True)
        write_json(run_dir / "training_log.json", {"history": history})
        if epochs_no_improve >= spec.patience:
            break
    train_seconds = round(time.perf_counter() - t_start, 3)
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    shutil.copy2(best_path, run_dir / "model.pt")
    for _tmp in (best_path, last_path):
        _tmp.unlink(missing_ok=True)
    t_inf = time.perf_counter()
    val_metrics = evaluate_aux_metrics_cached(model, feature_path, labels, n_path, mi_path, ml_path, val_frames, variant=spec.variant, edges=edges, centers=centers, device=device, batch_size=spec.eval_batch_size, num_workers=0)
    test_metrics = evaluate_aux_metrics_cached(model, feature_path, labels, n_path, mi_path, ml_path, test_frames, variant=spec.variant, edges=edges, centers=centers, device=device, batch_size=spec.eval_batch_size, num_workers=0)
    inf_ms = round((time.perf_counter() - t_inf) / max(1, len(val_frames) + len(test_frames)) * 1000.0, 3)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.startswith("cuda") else None
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1) if device.startswith("cuda") else None
    config_payload = {"spec": spec_to_dict(spec), "model_config": cfg.to_dict(), "parameter_count": model.parameter_count(), "device_info": device_info(device), "train_seconds": train_seconds, "peak_gpu_allocated_mb": peak_alloc, "peak_gpu_reserved_mb": peak_res, "best_epoch": best_epoch, "best_val_total": round(best_val, 8), "history": history}
    write_json(run_dir / "config.json", config_payload)
    write_json(run_dir / "training_log.json", {"history": history})
    summary = {
        "run_id": spec.run_id, "product": "near", "variant": spec.variant,
        "changed_variable": {"dfl_gamma": "次数头：33 箱 DFL；强度头：Gamma", "nb_gamma": "次数头：NB；强度头：Gamma"}[spec.variant],
        "seed": spec.seed, "device": device, "precision": spec.precision, "num_workers": spec.num_workers,
        "grad_checkpoint": spec.grad_checkpoint, "parameter_count": model.parameter_count(), "model_config": cfg.to_dict(),
        "batch_size": spec.batch_size, "grad_accum": spec.grad_accum, "learning_rate": spec.lr, "weight_decay": spec.weight_decay,
        "epochs": spec.epochs, "epochs_run": len(history), "best_epoch": best_epoch, "best_val_total": round(best_val, 8),
        "steps": len(history) * opt_steps_per_epoch, "steps_per_epoch": steps_per_epoch,
        "loss_weights": {"prob_bce": 1.0, "count": 0.2, "gamma_nll": 0.05, "gamma_smooth_l1": 0.02, "moe_aux": spec.moe_aux_weight},
        "dfl_bins": int(len(edges) - 1), "history": history, "train_seconds": train_seconds,
        "inference_ms_per_frame": inf_ms, "val": val_metrics, "test": test_metrics,
        "peak_gpu_allocated_mb": peak_alloc, "peak_gpu_reserved_mb": peak_res,
        "run_dir": str(run_dir), "generated_at": now_iso(),
        "note": "完整 swin_m + 27 通道上的辅助头单变量对照；test 只在训练结束后做最终报告；不写入正式 artifacts。",
    }
    write_json(summary_path, summary)
    del model, opt, train_loader
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    return summary


# ---------------------------------------------------------------------------
# GPU 算力门禁（PDF 第 11 页）：前向/反向/耗时/显存
# ---------------------------------------------------------------------------
def run_compute_smoke_swin_m(
    *,
    device: str = "auto",
    precision: str = "bf16",
    batch_sizes: Sequence[int] = (1, 2, 4),
    products: Sequence[str] = ("near", "h1x24"),
    grad_checkpoint_options: Sequence[bool] = (True, False),
    release_version: str = RELEASE_VERSION_DEFAULT,
) -> dict[str, Any]:
    resolved = resolve_device(device)
    out_dir = release_results_dir(release_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "generated_at": now_iso(),
        "environment": device_info(resolved),
        "requested_device": device,
        "resolved_device": resolved,
        "precision": precision,
        "feature_set": "v2_27",
        "input_shape_note": "[B, 24, 27, 65, 71]",
        "model": "swin_m full 4-stage Swin-V2 + 3 local MoE blocks",
        "config": swin_m_config(in_channels=D.FEATURE_CHANNELS_V2).to_dict(),
        "cases": [],
        "oom_cases": [],
        "pass": False,
    }
    cases = []
    for product in products:
        for use_gc in grad_checkpoint_options:
            for bs in batch_sizes:
                cases.append((product, use_gc, int(bs)))
    for product, use_gc, bs in cases:
        case: dict[str, Any] = {"product": product, "batch_size": bs, "grad_checkpoint": bool(use_gc), "precision": precision}
        try:
            cfg = swin_m_config(in_channels=D.FEATURE_CHANNELS_V2, grad_checkpoint=bool(use_gc))
            model = build_swin_m(product, cfg).to(resolved)
            model.train()
            if resolved.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, C.HISTORY_FRAMES, D.FEATURE_CHANNELS_V2, C.ROWS, C.COLS, device=resolved)
            y = (torch.rand(bs, model.num_outputs, C.ROWS, C.COLS, device=resolved) > 0.95).float()
            # warmup
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            with _autocast(resolved, precision):
                logits, aux = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, y) + 0.01 * aux
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            if resolved.startswith("cuda"):
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            with _autocast(resolved, precision):
                logits, aux = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, y) + 0.01 * aux
            fwd = time.perf_counter() - t0
            t1 = time.perf_counter()
            loss.backward()
            if resolved.startswith("cuda"):
                torch.cuda.synchronize()
            bwd = time.perf_counter() - t1
            if resolved.startswith("cuda"):
                peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
            else:
                peak_alloc = peak_res = None
            case.update(
                {
                    "ok": True,
                    "parameter_count": model.parameter_count(),
                    "forward_sec": round(fwd, 4),
                    "backward_sec": round(bwd, 4),
                    "step_sec": round(fwd + bwd, 4),
                    "loss": round(float(loss.detach().cpu()), 6),
                    "gpu_peak_allocated_mb": peak_alloc,
                    "gpu_peak_reserved_mb": peak_res,
                    "num_workers": 0,
                }
            )
            del model, opt, x, y, logits, aux, loss
            if resolved.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
        except torch.cuda.OutOfMemoryError as exc:
            case.update({"ok": False, "error": "CUDA out of memory"})
            result["oom_cases"].append({"product": product, "batch_size": bs, "grad_checkpoint": bool(use_gc), "error": str(exc)})
            if resolved.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            case.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        result["cases"].append(case)
        print(f"[swin_m/smoke] {product} bs={bs} gc={use_gc} -> ok={case.get('ok')} fwd={case.get('forward_sec')} bwd={case.get('backward_sec')} peak={case.get('gpu_peak_allocated_mb')}MB", flush=True)
    # 可行配置判定：near/h1x24 batch>=2 且开启 checkpoint 至少一个成功，并且无 OOM 的情况下记录
    feasible = [
        c for c in result["cases"]
        if c.get("ok") and c["batch_size"] >= 2 and c["product"] in ("near", "h1x24")
    ]
    result["pass"] = bool(feasible) if resolved.startswith("cuda") else bool(any(c.get("ok") for c in result["cases"]))
    result["recommended"] = (
        min(feasible, key=lambda c: (float(c.get("step_sec", 9e9)) / max(1, c["batch_size"]), float(c.get("gpu_peak_reserved_mb") or 9e9)))
        if feasible
        else None
    )
    write_json(out_dir / "compute_smoke_swin_m.json", result)
    return result
