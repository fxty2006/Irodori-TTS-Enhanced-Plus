from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent


def console_log(msg: str) -> None:
    """Print immediate progress/status messages to CMD console."""
    print(msg, flush=True)


def ensure_runtime_env() -> dict[str, str]:
    """Configure repo-relative cache and temporary directories to avoid polluting system drives."""
    hf_home = REPO_ROOT / "hf_cache"
    hf_datasets = hf_home / "datasets"
    torch_home = hf_home / "torch"
    tmp_dir = REPO_ROOT / ".tmp"
    gradio_tmp = tmp_dir / "gradio"

    for directory in (hf_home, hf_datasets, torch_home, tmp_dir, gradio_tmp):
        directory.mkdir(parents=True, exist_ok=True)

    defaults = {
        "HF_HOME": str(hf_home),
        "HF_DATASETS_CACHE": str(hf_datasets),
        "TORCH_HOME": str(torch_home),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "GRADIO_TEMP_DIR": str(gradio_tmp),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for key, val in defaults.items():
        os.environ.setdefault(key, val)

    merged = os.environ.copy()
    return merged


# Set environment before importing huggingface_hub / torch / irodori_tts runtime helpers.
ensure_runtime_env()

import numpy as np
import soundfile as sf
import torch

from irodori_tts.codec import DACVAECodec
from irodori_tts.inference_runtime import (
    RuntimeKey,
    SamplingRequest,
    clear_cached_runtime,
    default_runtime_device,
    download_hf_checkpoint,
    get_cached_runtime,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    save_wav,
)
from irodori_tts.speaker_inversion import (
    SPEAKER_EMBEDDING_KEY,
    SPEAKER_INVERSION_SAFETENSORS_SUFFIX,
    load_speaker_inversion_payload,
    save_speaker_inversion_safetensors,
)
from irodori_tts.text_normalization import normalize_text
from speaker_inversion_transcriber import DEFAULT_WHISPER_MODEL_ID, transcribe_files

WORKER_SCRIPT_PATH = REPO_ROOT / "speaker_inversion_worker.py"
WORKER_PROGRESS_PREFIX = "__SI_PROGRESS__ "
BUILTIN_PREVIEW_TEXT_PRESETS: dict[str, str] = {
    "抑揚・感情比較（驚き〜疑問〜笑顔・推奨）": "えっ、本当ですか！？…ちょっと待ってください。今日はなんだか、すごく楽しい一日になりそうですね！",
    "感情・息遣いテスト（動揺〜叫び）": "はぁ…っ、もう無理かも。ねぇ、聞いてる？お願いだから、置いていかないでっ！",
    "落ち着き・ナレーション比較": "静かな夜の図書館では、時計の秒針だけが規則正しく時を刻んでいます。",
    "標準挨拶（フラット確認用）": "こんにちは、音声合成のテストを行っています。",
}
CUSTOM_PREVIEW_PRESET_KEYS: tuple[str, ...] = (
    "カスタム 1（自由保存）",
    "カスタム 2（自由保存）",
    "カスタム 3（自由保存）",
    "カスタム 4（自由保存）",
    "カスタム 5（自由保存）",
)
ALL_PREVIEW_PRESET_KEYS: tuple[str, ...] = (
    *BUILTIN_PREVIEW_TEXT_PRESETS.keys(),
    *CUSTOM_PREVIEW_PRESET_KEYS,
)
SI_CONFIG_PATH = REPO_ROOT / "speaker_inversion_config.json"
EXPORT_SPEAKERS_BASE_DIR = REPO_ROOT / "models" / "speakers"
DEFAULT_EXPORT_PATTERN = "%date%/%話者名%_%step%"
DEFAULT_PREVIEW_PRESET_KEY = "抑揚・感情比較（驚き〜疑問〜笑顔・推奨）"
DEFAULT_PREVIEW_TEXT_VALUE = BUILTIN_PREVIEW_TEXT_PRESETS[DEFAULT_PREVIEW_PRESET_KEY]
DEFAULT_SI_CONFIG_PATH = REPO_ROOT / "configs" / "train_v4_small_speaker_inversion.yaml"
DEFAULT_BASE_MODEL_REPO = "Aratako/Irodori-TTS-v4.1-Small"
DEFAULT_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
DEFAULT_MODERNBERT_REPO = "sbintuitions/modernbert-ja-310m"

DIRECT_SOUNDFILE_EXTENSIONS = {".wav", ".flac", ".ogg"}
FFMPEG_MEDIA_EXTENSIONS = {
    ".mp3",
    ".m4a",
    ".aac",
    ".opus",
    ".wma",
    ".aiff",
    ".aif",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".m4v",
}
SUPPORTED_EXTENSIONS = DIRECT_SOUNDFILE_EXTENSIONS | FFMPEG_MEDIA_EXTENSIONS

TABLE_HEADERS = ["採用", "ファイル名", "秒数(s)", "文字起こしテキスト", "状態/警告"]


def get_allowed_paths() -> list[str]:
    """Return dynamic allowed paths relative to the repository location."""
    paths = [
        str(REPO_ROOT),
        str(REPO_ROOT / "data"),
        str(REPO_ROOT / "outputs"),
        str(REPO_ROOT / "models"),
        str(REPO_ROOT / ".tmp"),
    ]
    anchor = REPO_ROOT.anchor
    if anchor:
        paths.append(anchor)
    seen: list[str] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return seen


def sanitize_project_name(name: str | None) -> str:
    raw = str(name or "").strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw)
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" .")
    return cleaned or "default_speaker"


def get_project_dirs(project_name: str) -> dict[str, Path]:
    safe_name = sanitize_project_name(project_name)
    data_dir = REPO_ROOT / "data" / "speaker_inversion" / safe_name
    working_audio_dir = data_dir / "audio"
    latents_dir = data_dir / "latents"
    output_dir = REPO_ROOT / "outputs" / "speaker_inversion" / safe_name
    return {
        "safe_name": Path(safe_name),
        "data_dir": data_dir,
        "working_audio_dir": working_audio_dir,
        "latents_dir": latents_dir,
        "source_jsonl": data_dir / "source.jsonl",
        "manifest_jsonl": data_dir / "target_speaker_manifest.jsonl",
        "table_state_json": data_dir / "dataset_table.json",
        "output_dir": output_dir,
        "preview_dir": output_dir / "_preview",
    }


def resolve_ffmpeg() -> str | None:
    """Find ffmpeg on PATH or in Windows WinGet package folders."""
    for candidate_name in ("ffmpeg", "ffmpeg.exe"):
        found = shutil.which(candidate_name)
        if found:
            return found

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_links = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
            if winget_links.is_file():
                return str(winget_links)
            winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.is_dir():
                for match in sorted(winget_pkgs.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe")):
                    if match.is_file():
                        return str(match)
                for match in sorted(winget_pkgs.glob("**/ffmpeg.exe")):
                    if match.is_file():
                        return str(match)
    return None


def check_audiotools_available() -> tuple[bool, str]:
    try:
        import audiotools  # noqa: F401
        from audiotools import AudioSignal  # noqa: F401

        version = getattr(audiotools, "__version__", "installed")
        return True, str(version)
    except Exception as exc:
        return False, str(exc)


def _is_hf_repo_cached(repo_id: str) -> bool:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_files_only=True)
        return True
    except Exception:
        return False


def discover_local_base_checkpoints() -> list[str]:
    """List local .safetensors/.pt base checkpoints under models/ plus the default HF repo ID."""
    choices: list[str] = []
    models_dir = REPO_ROOT / "models"
    if models_dir.is_dir():
        found_paths = sorted(
            [
                *models_dir.rglob("*.safetensors"),
                *models_dir.rglob("*.pt"),
            ]
        )
        for path in found_paths:
            if path.name.endswith(SPEAKER_INVERSION_SAFETENSORS_SUFFIX):
                continue
            try:
                rel = path.relative_to(REPO_ROOT)
                choices.append(rel.as_posix())
            except ValueError:
                choices.append(str(path))
    if DEFAULT_BASE_MODEL_REPO not in choices:
        choices.append(DEFAULT_BASE_MODEL_REPO)
    return choices


def resolve_base_checkpoint_path(source: str) -> Path:
    """Resolve a local file path or Hugging Face repo ID into an actual checkpoint file path."""
    raw = str(source or "").strip()
    if not raw:
        raw = DEFAULT_BASE_MODEL_REPO

    candidate = Path(raw)
    if not candidate.is_absolute():
        rel_candidate = REPO_ROOT / candidate
        if rel_candidate.is_file():
            return rel_candidate.resolve()
    if candidate.is_file():
        return candidate.resolve()

    if candidate.suffix.lower() in {".pt", ".safetensors"}:
        raise FileNotFoundError(f"指定されたベースモデルファイルが見つかりません: {raw}")

    downloaded = Path(download_hf_checkpoint(raw)).resolve()
    return downloaded


def inspect_environment() -> dict[str, Any]:
    ensure_runtime_env()
    ffmpeg_path = resolve_ffmpeg()
    audiotools_ok, audiotools_info = check_audiotools_available()
    cuda_ok = torch.cuda.is_available()
    gpu_name = "CPUのみ"
    vram_gb = 0.0
    bf16_ok = False
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = float(props.total_memory) / (1024.0**3)
        bf16_ok = bool(torch.cuda.is_bf16_supported())

    local_ckpts = discover_local_base_checkpoints()
    has_local_base = any(Path(c).suffix.lower() in {".safetensors", ".pt"} for c in local_ckpts)

    return {
        "repo_root": str(REPO_ROOT),
        "hf_home": os.environ.get("HF_HOME", ""),
        "ffmpeg_path": ffmpeg_path,
        "audiotools_ok": audiotools_ok,
        "audiotools_info": audiotools_info,
        "cuda_ok": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_ok": bf16_ok,
        "local_base_checkpoints": local_ckpts,
        "has_local_base": has_local_base,
        "whisper_cached": _is_hf_repo_cached(DEFAULT_WHISPER_MODEL_ID),
        "dacvae_cached": _is_hf_repo_cached(DEFAULT_CODEC_REPO),
        "modernbert_cached": _is_hf_repo_cached(DEFAULT_MODERNBERT_REPO),
        "v41_small_cached": _is_hf_repo_cached(DEFAULT_BASE_MODEL_REPO),
    }


def format_environment_status_md(info: dict[str, Any]) -> str:
    ffmpeg_str = (
        f"✅ 検出済み (`{info['ffmpeg_path']}`)"
        if info["ffmpeg_path"]
        else "⚠️ 未検出（`.wav/.flac/.ogg` は利用可能。MP3/M4A/動画の自動変換を使う場合は `winget install Gyan.FFmpeg` 等で導入してください）"
    )
    at_str = (
        f"✅ 利用可能 (`{info['audiotools_info']}`)"
        if info["audiotools_ok"]
        else f"⚠️ 未検出（`-16.0 dB` ラウドネス正規化を無効化して処理する必要があります: {info['audiotools_info']}）"
    )
    gpu_str = (
        f"✅ `{info['gpu_name']}` ({info['vram_gb']:.1f} GB VRAM / bf16: {'対応' if info['bf16_ok'] else '非対応'})"
        if info["cuda_ok"]
        else "⚠️ GPU 未検出（CPU 実行は極めて低速になります）"
    )
    local_files = [c for c in info["local_base_checkpoints"] if Path(c).suffix.lower() in {".safetensors", ".pt"}]
    base_str = (
        f"✅ ローカル検出 ({', '.join(f'`{c}`' for c in local_files)})"
        if local_files
        else (
            f"✅ HF キャッシュ済み (`{DEFAULT_BASE_MODEL_REPO}`)"
            if info["v41_small_cached"]
            else f"ℹ️ 未配置（初回学習/試聴時に `{DEFAULT_BASE_MODEL_REPO}` を自動取得します）"
        )
    )
    cache_items = [
        f"`{DEFAULT_WHISPER_MODEL_ID}`: {'キャッシュ済み' if info['whisper_cached'] else '初回利用時DL'}",
        f"`{DEFAULT_CODEC_REPO}`: {'キャッシュ済み' if info['dacvae_cached'] else '初回利用時DL'}",
        f"`{DEFAULT_MODERNBERT_REPO}`: {'キャッシュ済み' if info['modernbert_cached'] else '初回学習時DL'}",
    ]
    return "\n".join(
        [
            f"- **実行場所 / キャッシュ先**: `{info['repo_root']}` / `{info['hf_home']}`",
            f"- **GPU**: {gpu_str}",
            f"- **FFmpeg**: {ffmpeg_str}",
            f"- **audiotools (ラウドネス正規化)**: {at_str}",
            f"- **ベースモデル (`v4.1-Small` / RF互換)**: {base_str}",
            f"- **文字起こし・前処理・トークナイザ**: " + " / ".join(cache_items),
            "- **対応形式仕様**: `.wav / .flac / .ogg` は `soundfile` で FFmpeg なしに直接処理、`.mp3 / .m4a / .aac / .mp4 / .mov / .mkv / .webm` 等は `ffmpeg` 経由で一時 WAV 変換して処理します。",
            "- **重要制約**: 本 UI の標準設定 (`configs/train_v4_small_speaker_inversion.yaml`) は **v4.1-Small / v4-Small (RF 学習モデル) 専用**です。`v4-Large` 等は隠れ次元が異なるため互換性がありません。",
        ]
    )


def convert_media_to_wav(src_path: Path, dst_wav_path: Path, ffmpeg_path: str) -> None:
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_wav_path),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    if proc.returncode != 0 or not dst_wav_path.is_file() or dst_wav_path.stat().st_size == 0:
        err_detail = (proc.stderr or proc.stdout or "unknown ffmpeg error").strip()
        raise RuntimeError(f"FFmpeg conversion failed for {src_path.name}: {err_detail}")


def inspect_audio_file(audio_path: Path) -> tuple[float, int, float, str]:
    """Return (duration_sec, sample_rate, peak_amp, warning_status)."""
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if data.size == 0 or sr <= 0:
        return 0.0, int(sr), 0.0, "⚠️ 読込不可/空音声"
    duration_sec = round(float(data.shape[0]) / float(sr), 2)
    peak_amp = float(np.max(np.abs(data)))
    warnings: list[str] = []
    if duration_sec < 1.0:
        warnings.append("⚠️ 1秒未満(短すぎ)")
    elif duration_sec > 30.0:
        warnings.append("⚠️ 30秒超過(長尺注意)")
    if peak_amp < 1e-4:
        warnings.append("⚠️ 無音疑い")
    status = " / ".join(warnings) if warnings else "OK"
    return duration_sec, int(sr), peak_amp, status


def _allocate_unique_target(target_dir: Path, stem: str, ext: str) -> Path:
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" .") or "clip"
    candidate = target_dir / f"{safe_stem}{ext}"
    counter = 1
    while candidate.exists():
        candidate = target_dir / f"{safe_stem}_{counter}{ext}"
        counter += 1
    return candidate


def normalize_table_rows(raw_rows: Any) -> list[list[Any]]:
    """Coerce Gradio Dataframe payloads (list-of-lists or pandas.DataFrame) into normalized rows."""
    if raw_rows is None:
        return []
    if hasattr(raw_rows, "values") and hasattr(raw_rows, "columns"):
        records = raw_rows.values.tolist()
    elif isinstance(raw_rows, list):
        records = raw_rows
    else:
        return []

    normalized: list[list[Any]] = []
    for row in records:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        filename = str(row[1] if len(row) > 1 else "").strip()
        if not filename:
            continue
        adopted = bool(row[0])
        try:
            dur = round(float(row[2]), 2) if len(row) > 2 and row[2] not in ("", None) else 0.0
        except (TypeError, ValueError):
            dur = 0.0
        text = "" if (len(row) <= 3 or row[3] is None) else str(row[3])
        status = "" if (len(row) <= 4 or row[4] is None) else str(row[4])
        normalized.append([adopted, filename, dur, text, status])
    return normalized


def load_dataset_state(project_name: str) -> tuple[list[list[Any]], str]:
    dirs = get_project_dirs(project_name)
    state_path = dirs["table_state_json"]
    if not state_path.is_file():
        return [], f"新規プロジェクト: `{dirs['safe_name']}`"
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        rows = normalize_table_rows(payload.get("rows", []))
    except Exception as exc:
        return [], f"⚠️ プロジェクト設定の読込に失敗しました: {exc}"

    # Refresh duration/warnings from actual audio files on disk.
    working_dir = dirs["working_audio_dir"]
    refreshed: list[list[Any]] = []
    missing = 0
    for adopted, filename, dur, text, status in rows:
        audio_path = working_dir / filename
        if audio_path.is_file():
            actual_dur, _, _, actual_status = inspect_audio_file(audio_path)
            refreshed.append([adopted, filename, actual_dur, text, actual_status])
        else:
            missing += 1
            refreshed.append([False, filename, dur, text, "⚠️ 音声ファイル欠損"])
    msg = f"プロジェクト `{dirs['safe_name']}` を読み込みました（{len(refreshed)} 件"
    if missing:
        msg += f" / 欠損 {missing} 件"
    msg += "）。"
    return refreshed, msg


def save_dataset_state(project_name: str, raw_rows: Any) -> Path:
    dirs = get_project_dirs(project_name)
    dirs["data_dir"].mkdir(parents=True, exist_ok=True)
    rows = normalize_table_rows(raw_rows)
    payload = {
        "project_name": str(dirs["safe_name"]),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": rows,
    }
    dirs["table_state_json"].write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return dirs["table_state_json"]


def clear_project_working_data(project_name: str) -> tuple[dict[str, int], str]:
    """
    Clear Step 1 dataset table plus working-copy audio files and Step 2 preprocessed files
    strictly under data/speaker_inversion/<safe_name>/.
    Original user source folders and trained checkpoints under outputs/ are never touched.
    """
    if TRAINING_MANAGER.is_running():
        raise RuntimeError("学習実行中は作業データをクリアできません。完了または停止後に実行してください。")

    dirs = get_project_dirs(project_name)
    base_si_data = (REPO_ROOT / "data" / "speaker_inversion").resolve()
    data_dir = dirs["data_dir"].resolve()
    if not data_dir.is_relative_to(base_si_data) or data_dir == base_si_data:
        raise ValueError(f"不正な作業データ削除先パスを検出しました: {data_dir}")

    audio_deleted = 0
    latents_deleted = 0
    manifest_deleted = 0
    index_deleted = 0
    failed_items: list[str] = []

    working_dir = dirs["working_audio_dir"]
    if working_dir.is_dir():
        for item in sorted(working_dir.iterdir()):
            if item.is_file():
                try:
                    item.unlink()
                    audio_deleted += 1
                except OSError as exc:
                    failed_items.append(f"audio/{item.name}: {exc}")

    latents_dir = dirs["latents_dir"]
    if latents_dir.is_dir():
        for pt_file in sorted(latents_dir.glob("*.pt")):
            if pt_file.is_file():
                try:
                    pt_file.unlink()
                    latents_deleted += 1
                except OSError as exc:
                    failed_items.append(f"latents/{pt_file.name}: {exc}")

    for meta_file in (dirs["source_jsonl"], dirs["manifest_jsonl"]):
        if meta_file.is_file():
            try:
                meta_file.unlink()
                manifest_deleted += 1
            except OSError as exc:
                failed_items.append(f"{meta_file.name}: {exc}")

    if data_dir.is_dir():
        for idx_file in sorted(data_dir.glob("*.irodori_index.pt")):
            if idx_file.is_file():
                try:
                    idx_file.unlink()
                    index_deleted += 1
                except OSError as exc:
                    failed_items.append(f"{idx_file.name}: {exc}")

    save_dataset_state(project_name, [])

    counts = {
        "audio_deleted": audio_deleted,
        "latents_deleted": latents_deleted,
        "manifest_deleted": manifest_deleted,
        "index_deleted": index_deleted,
        "failed_count": len(failed_items),
    }
    summary = (
        f"一覧と作業データをクリアしました（コピー音声削除: {audio_deleted} 件 / "
        f"Latent削除: {latents_deleted} 件 / マニフェスト類削除: {manifest_deleted + index_deleted} 件）。"
        "※元フォルダの原本ファイルおよび outputs/ の学習済み成果物は保持されています。"
    )
    if failed_items:
        summary += "\n⚠️ 一部ファイルは削除できませんでした（他プロセスが使用中の可能性）:\n- " + "\n- ".join(failed_items)
    console_log(f"[Step1][完全クリア] project={dirs['safe_name']} / {summary}")
    return counts, summary


def scan_folder_media(folder_path: str) -> list[Path]:
    target = Path(str(folder_path or "").strip())
    if not target.is_dir():
        raise FileNotFoundError(f"指定されたフォルダが見つかりません: {folder_path}")
    matched = [
        p
        for p in sorted(target.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return matched


def ingest_media_files(
    project_name: str,
    file_paths: list[str | Path],
    existing_rows: Any = None,
) -> tuple[list[list[Any]], str]:
    """Ingest uploaded or scanned audio/video files into the project directory."""
    dirs = get_project_dirs(project_name)
    working_dir = dirs["working_audio_dir"]
    working_dir.mkdir(parents=True, exist_ok=True)

    rows = normalize_table_rows(existing_rows)
    by_filename: dict[str, int] = {r[1]: i for i, r in enumerate(rows)}

    ffmpeg_path: str | None = None
    ffmpeg_checked = False
    added = 0
    converted = 0
    errors: list[str] = []
    total = len(file_paths)
    console_log(f"[Step1][取込開始] project={dirs['safe_name']} / 対象={total} 件")

    for idx, src in enumerate(file_paths, start=1):
        src_path = Path(src)
        if not src_path.is_file():
            err_line = f"{src_path.name}: ファイルが存在しません"
            console_log(f"[Step1][取込エラー] ({idx}/{total}) {err_line}")
            errors.append(err_line)
            continue

        ext = src_path.suffix.lower()
        if ext in DIRECT_SOUNDFILE_EXTENSIONS:
            dst_path = _allocate_unique_target(working_dir, src_path.stem, ext)
            shutil.copy2(str(src_path), str(dst_path))
            console_log(f"[Step1][音声コピー ({idx}/{total})] {src_path.name} -> {dst_path.name}")
        elif ext in FFMPEG_MEDIA_EXTENSIONS:
            if not ffmpeg_checked:
                ffmpeg_path = resolve_ffmpeg()
                ffmpeg_checked = True
            if ffmpeg_path is None:
                err_line = (
                    f"{src_path.name}: FFmpeg が未検出のため自動変換できません（.wav/.flac/.ogg を使うか `winget install Gyan.FFmpeg` で FFmpeg を導入してください）"
                )
                console_log(f"[Step1][取込スキップ] ({idx}/{total}) {err_line}")
                errors.append(err_line)
                continue
            dst_path = _allocate_unique_target(working_dir, src_path.stem, ".wav")
            try:
                console_log(f"[Step1][FFmpeg変換 ({idx}/{total})] {src_path.name} -> {dst_path.name}")
                convert_media_to_wav(src_path, dst_path, ffmpeg_path)
                converted += 1
            except Exception as exc:
                err_line = f"{src_path.name}: {exc}"
                console_log(f"[Step1][FFmpeg変換エラー] ({idx}/{total}) {err_line}")
                errors.append(err_line)
                continue
        else:
            err_line = f"{src_path.name}: 非対応拡張子 ({ext})"
            console_log(f"[Step1][取込スキップ] ({idx}/{total}) {err_line}")
            errors.append(err_line)
            continue

        try:
            dur, _, _, warn = inspect_audio_file(dst_path)
        except Exception as exc:
            dst_path.unlink(missing_ok=True)
            err_line = f"{src_path.name}: 音声読込エラー ({exc})"
            console_log(f"[Step1][読込エラー] ({idx}/{total}) {err_line}")
            errors.append(err_line)
            continue

        new_row = [True, dst_path.name, dur, "", warn]
        if dst_path.name in by_filename:
            rows[by_filename[dst_path.name]] = new_row
        else:
            by_filename[dst_path.name] = len(rows)
            rows.append(new_row)
        added += 1

    save_dataset_state(project_name, rows)
    console_log(
        f"[Step1][取込完了] 追加={added} 件（FFmpeg変換={converted} 件）/ スキップ・エラー={len(errors)} 件 / 合計={len(rows)} 件"
    )
    msg_parts = [f"追加: {added} 件（うち FFmpeg 変換: {converted} 件） / 現在の合計: {len(rows)} 件"]
    if errors:
        msg_parts.append("エラー/スキップ:\n- " + "\n- ".join(errors))
    return rows, "\n".join(msg_parts)


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_worker_subprocess(
    task: str,
    request_payload: dict[str, Any],
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Run heavy GPU step in a short-lived subprocess so VRAM/RAM are completely freed on exit."""
    env = ensure_runtime_env()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    tmp_dir = REPO_ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:12]
    req_path = tmp_dir / f"si_worker_{task}_{token}_req.json"
    res_path = tmp_dir / f"si_worker_{task}_{token}_res.json"
    req_path.write_text(json.dumps(request_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        str(WORKER_SCRIPT_PATH),
        task,
        "--request",
        str(req_path),
        "--result",
        str(res_path),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc: subprocess.Popen[bytes] | None = None
    stream_logs: list[str] = []

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=creationflags,
        )
        assert proc.stdout is not None
        while True:
            raw_line = proc.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith(WORKER_PROGRESS_PREFIX):
                raw_json = line[len(WORKER_PROGRESS_PREFIX) :]
                try:
                    payload = json.loads(raw_json)
                    if on_progress is not None and isinstance(payload, dict):
                        on_progress(payload)
                    continue
                except Exception:
                    pass
            if line:
                console_log(line)
                stream_logs.append(line)

        rc = proc.wait()
        res_data: dict[str, Any] = {}
        if res_path.is_file():
            try:
                loaded = json.loads(res_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    res_data = loaded
            except Exception as exc:
                raise RuntimeError(f"ワーカー結果 JSON の読込に失敗しました: {exc}") from exc

        if rc != 0 or not bool(res_data.get("ok", False)):
            err_detail = str(res_data.get("error") or f"ワーカープロセスが異常終了しました (task={task}, exit={rc})")
            raise RuntimeError(err_detail)
        return res_data, stream_logs
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_process_tree(proc)
        req_path.unlink(missing_ok=True)
        res_path.unlink(missing_ok=True)


def transcribe_project_rows(
    project_name: str,
    raw_rows: Any,
    *,
    only_missing: bool = True,
    device: str = "auto",
    progress_cb: Callable[[int, int, str], None] | None = None,
    use_subprocess: bool = True,
) -> tuple[list[list[Any]], str]:
    dirs = get_project_dirs(project_name)
    working_dir = dirs["working_audio_dir"]
    rows = normalize_table_rows(raw_rows)
    if not rows:
        msg = "音声ファイルが登録されていません。Step 1 で音声を追加してください。"
        console_log(f"[Step1][文字起こし中止] {msg}")
        return rows, msg

    target_indices: list[int] = []
    target_paths: list[Path] = []
    for idx, row in enumerate(rows):
        adopted, filename, _, text, _ = row
        if not adopted:
            continue
        if only_missing and str(text).strip() != "":
            continue
        audio_path = working_dir / filename
        if audio_path.is_file():
            target_indices.append(idx)
            target_paths.append(audio_path)

    if not target_paths:
        save_dataset_state(project_name, rows)
        msg = "文字起こし対象の行がありません（採用OFFまたは全行テキスト入力済み）。"
        console_log(f"[Step1][文字起こしスキップ] {msg}")
        return rows, msg

    console_log(f"[Step1][文字起こし開始] project={dirs['safe_name']} / 対象={len(target_paths)} 件")
    # Free preview inference runtime before loading Whisper so VRAM does not collide.
    clear_cached_runtime()
    try:
        if use_subprocess and WORKER_SCRIPT_PATH.is_file():
            def _on_worker_progress(ev: dict[str, Any]) -> None:
                if progress_cb is not None:
                    progress_cb(
                        int(ev.get("done", 0)),
                        int(ev.get("total", len(target_paths))),
                        str(ev.get("label", "")),
                    )

            res_data, _ = _run_worker_subprocess(
                "transcribe",
                {
                    "audio_paths": [str(p) for p in target_paths],
                    "model_id": DEFAULT_WHISPER_MODEL_ID,
                    "device": device,
                    "local_files_only": False,
                    "max_new_tokens": 256,
                },
                on_progress=_on_worker_progress,
            )
            transcripts = [str(t) for t in res_data.get("transcripts", [])]
            logs = [str(line) for line in res_data.get("logs", [])]
            mem_msg = "[Step1][メモリ解放] 文字起こしサブプロセス終了により VRAM・システムメモリを完全解放しました。"
            console_log(mem_msg)
            logs.append(mem_msg)
        else:
            transcripts, logs = transcribe_files(
                target_paths,
                device=device,
                local_files_only=False,
                progress_cb=progress_cb,
            )
    except Exception as exc:
        err_msg = f"❌ 文字起こし中にエラーが発生しました: {exc}"
        console_log(f"[Step1][文字起こし][ERROR] {exc}")
        return rows, err_msg

    for row_idx, transcript in zip(target_indices, transcripts):
        if transcript:
            rows[row_idx][3] = transcript

    saved_state = save_dataset_state(project_name, rows)
    console_log(f"[Step1][保存完了] テーブル状態を保存しました: {saved_state}")
    return rows, "\n".join(logs)


def prepare_dataset_and_latents(
    project_name: str,
    raw_rows: Any,
    *,
    use_loudness_norm: bool = True,
    device: str = "auto",
    progress_cb: Callable[[float, str], None] | None = None,
    use_subprocess: bool = True,
) -> tuple[bool, str]:
    """
    Save source.jsonl, validate normalized text, encode audio with DACVAECodec directly,
    and write target_speaker_manifest.jsonl + latents/*.pt.
    """
    ensure_runtime_env()
    dirs = get_project_dirs(project_name)
    rows = normalize_table_rows(raw_rows)
    save_dataset_state(project_name, rows)

    working_dir = dirs["working_audio_dir"]
    latents_dir = dirs["latents_dir"]
    latents_dir.mkdir(parents=True, exist_ok=True)

    adopted_items: list[tuple[Path, str, str]] = []
    skipped_reasons: list[str] = []
    empty_norm_files: list[str] = []

    for row in rows:
        adopted, filename, _, raw_text, _ = row
        if not adopted:
            skipped_reasons.append(f"{filename} (採用OFF)")
            continue
        cleaned_raw = str(raw_text).strip()
        if not cleaned_raw:
            skipped_reasons.append(f"{filename} (テキスト空)")
            continue
        audio_path = working_dir / filename
        if not audio_path.is_file():
            skipped_reasons.append(f"{filename} (ファイル欠損)")
            continue
        norm_text = normalize_text(cleaned_raw)
        if not norm_text.strip():
            empty_norm_files.append(filename)
            continue
        adopted_items.append((audio_path, cleaned_raw, norm_text))

    if empty_norm_files:
        msg = (
            "正規化後 (normalize_text) に空文字になる行があるため中止しました。\n対象: "
            + ", ".join(empty_norm_files)
        )
        console_log(f"[Step2][中止] {msg}")
        return False, msg
    if not adopted_items:
        msg = "前処理できる有効な行（採用ON ＋ テキスト非空）がありません。"
        console_log(f"[Step2][中止] {msg}")
        return False, msg

    norm_db: float | None = -16.0 if use_loudness_norm else None
    audiotools_warning = ""
    if norm_db is not None:
        at_ok, at_err = check_audiotools_available()
        if not at_ok:
            norm_db = None
            audiotools_warning = (
                f"⚠️ audiotools が利用できないためラウドネス正規化 (-16.0 dB) をスキップしました: {at_err}"
            )
            console_log(f"[Step2][WARNING] {audiotools_warning}")

    console_log(
        f"[Step2][前処理開始] project={dirs['safe_name']} / 有効={len(adopted_items)} 件 / norm_db={norm_db}"
    )
    if progress_cb is not None:
        progress_cb(0.05, "source.jsonl 書出し中...")

    # Clear cached preview runtime to avoid VRAM fragmentation during DACVAE encoding.
    clear_cached_runtime()

    with dirs["source_jsonl"].open("w", encoding="utf-8") as sf_out:
        for audio_path, cleaned_raw, _ in adopted_items:
            try:
                rel_audio = audio_path.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                rel_audio = str(audio_path)
            sf_out.write(json.dumps({"audio": rel_audio, "text": cleaned_raw}, ensure_ascii=False) + "\n")
    console_log(f"[Step2][source.jsonl作成完了] {dirs['source_jsonl']} ({len(adopted_items)} 件)")

    resolved_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    encode_logs: list[str] = []
    manifest_count = 0

    for cache_file in dirs["data_dir"].glob("*.irodori_index.pt"):
        cache_file.unlink(missing_ok=True)
    for old_pt in latents_dir.glob("*.pt"):
        old_pt.unlink(missing_ok=True)

    if use_subprocess and WORKER_SCRIPT_PATH.is_file():
        try:
            def _on_latent_progress(ev: dict[str, Any]) -> None:
                if progress_cb is not None:
                    progress_cb(float(ev.get("ratio", 0.0)), str(ev.get("desc", "")))

            worker_items = [
                {
                    "idx": idx,
                    "audio_path": str(audio_path),
                    "norm_text": norm_text,
                }
                for idx, (audio_path, _, norm_text) in enumerate(adopted_items, start=1)
            ]
            res_data, _ = _run_worker_subprocess(
                "prepare_latents",
                {
                    "codec_repo": DEFAULT_CODEC_REPO,
                    "device": resolved_device,
                    "norm_db": norm_db,
                    "latents_dir": str(latents_dir),
                    "manifest_jsonl": str(dirs["manifest_jsonl"]),
                    "items": worker_items,
                },
                on_progress=_on_latent_progress,
            )
            encode_logs = [str(line) for line in res_data.get("encode_logs", [])]
            manifest_count = int(res_data.get("count", len(adopted_items)))
            mem_msg = "[Step2][メモリ解放] Latent 生成サブプロセス終了により VRAM・システムメモリを完全解放しました。"
            console_log(mem_msg)
        except Exception as exc:
            err_msg = f"❌ Step 2 前処理中にエラーが発生しました: {exc}"
            console_log(f"[Step2][ERROR] {err_msg}")
            return False, err_msg
    else:
        codec: DACVAECodec | None = None
        wav: torch.Tensor | None = None
        latent_btd: torch.Tensor | None = None
        manifest_records: list[dict[str, Any]] = []
        total = len(adopted_items)

        try:
            console_log(f"[Step2][Codec読込中] {DEFAULT_CODEC_REPO} (device={resolved_device})...")
            if progress_cb is not None:
                progress_cb(0.15, "DACVAECodec モデル読込中...")

            codec = DACVAECodec.load(
                repo_id=DEFAULT_CODEC_REPO,
                device=resolved_device,
                deterministic_encode=True,
                deterministic_decode=True,
                normalize_db=norm_db,
            )
            console_log("[Step2][Codec読込完了] 音声の Latent エンコードを開始します。")

            for idx, (audio_path, _, norm_text) in enumerate(adopted_items, start=1):
                if progress_cb is not None:
                    progress_cb(0.15 + 0.80 * ((idx - 1) / max(1, total)), f"Latent生成 ({idx}/{total}): {audio_path.name}")
                data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
                wav = torch.from_numpy(np.ascontiguousarray(data.T)).unsqueeze(0)
                with torch.inference_mode():
                    latent_btd = codec.encode_waveform(wav, int(sr))
                latent_td = latent_btd.squeeze(0).detach().to(device="cpu", dtype=torch.float32).contiguous()
                del wav, latent_btd
                wav = None
                latent_btd = None

                pt_name = f"{idx:04d}_{audio_path.stem}.pt"
                pt_path = latents_dir / pt_name
                torch.save(latent_td, pt_path)
                num_frames = int(latent_td.shape[0])
                latent_shape = tuple(latent_td.shape)
                del latent_td

                manifest_records.append(
                    {
                        "text": norm_text,
                        "latent_path": f"latents/{pt_name}",
                        "num_frames": num_frames,
                    }
                )
                step_line = f"  [{idx}/{total}] {audio_path.name} -> {pt_name} shape={latent_shape}"
                console_log(f"[Step2][Latent生成] {step_line.strip()}")
                encode_logs.append(step_line)
        except Exception as exc:
            err_msg = f"❌ Step 2 前処理中にエラーが発生しました: {exc}"
            console_log(f"[Step2][ERROR] {err_msg}")
            return False, err_msg
        finally:
            wav = None
            latent_btd = None
            if codec is not None:
                try:
                    codec.model.to("cpu")
                except Exception:
                    pass
                del codec
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()

        with dirs["manifest_jsonl"].open("w", encoding="utf-8") as mf_out:
            for rec in manifest_records:
                mf_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest_count = len(manifest_records)

    if progress_cb is not None:
        progress_cb(1.0, "前処理完了")

    console_log(
        f"[Step2][完了] ✅ 前処理完了（生成数={manifest_count} 件 / manifest={dirs['manifest_jsonl']}）"
    )
    lines = [
        f"✅ 前処理が完了しました（生成数: {manifest_count} 件 / Device: {resolved_device} / norm_db={norm_db}）",
        f"- source.jsonl: {dirs['source_jsonl']}",
        f"- manifest: {dirs['manifest_jsonl']}",
        f"- latents: {latents_dir}",
    ]
    if audiotools_warning:
        lines.append(audiotools_warning)
    if skipped_reasons:
        lines.append(f"- スキップ ({len(skipped_reasons)} 件): " + ", ".join(skipped_reasons[:10]) + (" ..." if len(skipped_reasons) > 10 else ""))
    lines.extend(encode_logs)
    return True, "\n".join(lines)


def _format_duration_ja(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}時間{minutes:02d}分{secs:02d}秒"
    return f"{minutes}分{secs:02d}秒"


@dataclass
class TrainingSnapshot:
    status: str  # idle | running | completed | stopped | failed
    pid: int | None
    returncode: int | None
    command_str: str
    log_text: str
    eta_summary: str = "待機中（未実行）"


class TrainingManager:
    """Thread-safe subprocess manager for train.py Speaker Inversion jobs."""

    _STEP_PATTERN = re.compile(r"\bstep=(\d+)\b")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._status: str = "idle"
        self._returncode: int | None = None
        self._command_str: str = ""
        self._log_lines: deque[str] = deque(maxlen=400)
        self._stop_requested: bool = False
        self._max_steps: int = 0
        self._save_every: int = 250
        self._train_start_mono: float | None = None
        self._first_step: int | None = None
        self._first_step_mono: float | None = None
        self._last_step: int = 0
        self._last_block_step: int = 0
        self._last_block_mono: float | None = None
        self._measured_block_sec: float | None = None
        self._measured_block_steps: int = 0
        self._eta_summary: str = "待機中（未実行）"

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _update_progress_from_line_locked(self, stripped: str) -> None:
        match = self._STEP_PATTERN.search(stripped)
        if not match:
            return
        cur_step = int(match.group(1))
        now = time.monotonic()
        self._last_step = cur_step
        if self._train_start_mono is None:
            self._train_start_mono = now
        total_elapsed = now - self._train_start_mono

        if self._first_step is None:
            self._first_step = cur_step
            self._first_step_mono = now
            self._last_block_step = cur_step
            self._last_block_mono = now
            pct = (100.0 * cur_step / self._max_steps) if self._max_steps > 0 else 0.0
            self._eta_summary = (
                f"📊 進捗: {cur_step} / {self._max_steps} step ({pct:.1f}%) | "
                f"起動〜初回計測: {_format_duration_ja(total_elapsed)}（次ログから速度・残り時間を算出）"
            )
            return

        if (
            self._save_every > 0
            and self._last_block_mono is not None
            and (cur_step - self._last_block_step) >= self._save_every
        ):
            self._measured_block_steps = cur_step - self._last_block_step
            self._measured_block_sec = now - self._last_block_mono
            self._last_block_step = cur_step
            self._last_block_mono = now

        step_span = cur_step - self._first_step
        if step_span <= 0 or self._first_step_mono is None:
            return

        cum_pace = (now - self._first_step_mono) / float(step_span)
        if self._measured_block_sec is not None and self._measured_block_steps > 0:
            active_pace = self._measured_block_sec / float(self._measured_block_steps)
            block_text = (
                f"直近{self._measured_block_steps}step実測: {_format_duration_ja(self._measured_block_sec)}"
            )
        else:
            active_pace = cum_pace
            est_block = active_pace * max(1, self._save_every)
            block_text = (
                f"{self._save_every}step換算目安: 約{_format_duration_ja(est_block)}"
            )

        remaining_steps = max(0, self._max_steps - cur_step)
        eta_sec = active_pace * float(remaining_steps)
        finish_str = (datetime.now() + timedelta(seconds=eta_sec)).strftime("%H:%M:%S")
        pct = (100.0 * cur_step / self._max_steps) if self._max_steps > 0 else 0.0
        self._eta_summary = (
            f"📊 進捗: {cur_step} / {self._max_steps} step ({pct:.1f}%) | "
            f"経過: {_format_duration_ja(total_elapsed)} | "
            f"ペース: {active_pace:.2f}秒/step ({block_text}) | "
            f"終了まで約 {_format_duration_ja(eta_sec)}（予定 {finish_str} 頃）"
        )
        console_log(f"[Step3][進捗] {self._eta_summary}")

    def _append_chunk_locked(self, chunk: str) -> None:
        text = chunk.replace("\r\n", "\n").replace("\r", "\n")
        for line in text.split("\n"):
            stripped = line.rstrip()
            if stripped:
                self._log_lines.append(stripped)
                console_log(f"[Step3][train] {stripped}")
                self._update_progress_from_line_locked(stripped)

    def _read_stream(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        try:
            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    break
                decoded = raw_line.decode("utf-8", errors="replace")
                with self._lock:
                    self._append_chunk_locked(decoded)
        finally:
            rc = proc.wait()
            with self._lock:
                self._returncode = rc
                total_elapsed = (
                    (time.monotonic() - self._train_start_mono)
                    if self._train_start_mono is not None
                    else 0.0
                )
                elapsed_text = _format_duration_ja(total_elapsed)
                if self._stop_requested:
                    self._status = "stopped"
                    self._eta_summary = (
                        f"🟡 安全停止 ({self._last_step} / {self._max_steps} step | 総経過: {elapsed_text})"
                    )
                    end_msg = f"[Step3][停止] ユーザー操作により安全停止しました (exit={rc} / 経過={elapsed_text})。"
                elif rc == 0:
                    self._status = "completed"
                    self._eta_summary = (
                        f"✅ 学習完了 ({self._max_steps} / {self._max_steps} step | 総所要時間: {elapsed_text})"
                    )
                    end_msg = f"[Step3][完了] ✅ Speaker Inversion 学習が正常完了しました (exit=0 / 総時間={elapsed_text})。"
                else:
                    self._status = "failed"
                    self._eta_summary = (
                        f"🔴 エラー終了 (exit={rc} | {self._last_step} / {self._max_steps} step | 経過={elapsed_text})"
                    )
                    end_msg = f"[Step3][ERROR] ❌ 学習プロセスがエラー終了しました (exit={rc} / 経過={elapsed_text})。"
                self._log_lines.append(end_msg)
                console_log(end_msg)

    def start(
        self,
        *,
        project_name: str,
        base_model_source: str,
        config_path_raw: str,
        max_steps: int,
        save_every: int,
        batch_size: int,
        grad_accum: int,
        num_workers: int,
        learning_rate: float,
        si_tokens: int,
        precision: str,
        init_embedding_path: str = "",
        seed: int = 0,
    ) -> TrainingSnapshot:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._snapshot_locked()

        dirs = get_project_dirs(project_name)
        manifest_path = dirs["manifest_jsonl"]
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"target_speaker_manifest.jsonl が見つかりません。先に Step 2 を実行してください: {manifest_path}"
            )

        cfg_path = Path(str(config_path_raw or DEFAULT_SI_CONFIG_PATH).strip())
        if not cfg_path.is_absolute():
            cfg_path = (REPO_ROOT / cfg_path).resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"設定ファイルが見つかりません: {cfg_path}")

        clear_cached_runtime()
        console_log(f"[Step3][開始] ベースモデル解決中: {base_model_source}")
        resolved_ckpt = resolve_base_checkpoint_path(base_model_source)
        output_dir = dirs["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)

        max_steps_i = max(1, int(max_steps))
        save_every_i = max(1, int(save_every))
        log_every = 20 if max_steps_i >= 100 else max(1, min(5, max_steps_i // 4 or 1))
        cmd = [
            sys.executable,
            str(REPO_ROOT / "train.py"),
            "--config",
            str(cfg_path),
            "--manifest",
            str(manifest_path),
            "--init-checkpoint",
            str(resolved_ckpt),
            "--output-dir",
            str(output_dir),
            "--batch-size",
            str(max(1, int(batch_size))),
            "--gradient-accumulation-steps",
            str(max(1, int(grad_accum))),
            "--num-workers",
            str(max(0, int(num_workers))),
            "--max-steps",
            str(max_steps_i),
            "--save-every",
            str(save_every_i),
            "--log-every",
            str(log_every),
            "--lr",
            str(float(learning_rate)),
            "--speaker-inversion-tokens",
            str(max(1, int(si_tokens))),
            "--precision",
            str(precision).strip().lower(),
            "--seed",
            str(int(seed)),
            "--no-progress",
        ]

        init_emb = str(init_embedding_path or "").strip()
        if init_emb:
            emb_path = Path(init_emb)
            if not emb_path.is_file():
                raise FileNotFoundError(f"初期埋め込みファイルが見つかりません: {emb_path}")
            cmd.extend(["--speaker-inversion-init-embedding", str(emb_path.resolve())])

        env = ensure_runtime_env()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        creationflags = (
            (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
            if os.name == "nt"
            else 0
        )

        with self._lock:
            self._log_lines.clear()
            self._stop_requested = False
            self._returncode = None
            self._status = "running"
            self._max_steps = max_steps_i
            self._save_every = save_every_i
            self._train_start_mono = time.monotonic()
            self._first_step = None
            self._first_step_mono = None
            self._last_step = 0
            self._last_block_step = 0
            self._last_block_mono = self._train_start_mono
            self._measured_block_sec = None
            self._measured_block_steps = 0
            self._eta_summary = f"モデル読込・初回ステップ計測中 (0 / {max_steps_i} step)..."
            self._command_str = " ".join(cmd)
            m1 = f"[Step3][準備] ベースモデル解決済み: {resolved_ckpt}"
            m2 = f"[Step3][準備] 実行コマンド: {self._command_str}"
            self._log_lines.append(m1)
            self._log_lines.append(m2)
            console_log(m1)
            console_log(m2)
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                creationflags=creationflags,
            )
            self._reader_thread = threading.Thread(
                target=self._read_stream,
                args=(self._proc,),
                daemon=True,
            )
            self._reader_thread.start()
            return self._snapshot_locked()

    def stop(self) -> TrainingSnapshot:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return self._snapshot_locked()
            self._stop_requested = True
            stop_msg = "[Step3][停止要求] 停止要求を受け付けました。プロセスツリーを終了しています..."
            self._log_lines.append(stop_msg)
            console_log(stop_msg)

        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            proc.terminate()
        return self.snapshot()

    def _snapshot_locked(self) -> TrainingSnapshot:
        return TrainingSnapshot(
            status=self._status,
            pid=self._proc.pid if self._proc is not None else None,
            returncode=self._returncode,
            command_str=self._command_str,
            log_text="\n".join(self._log_lines),
            eta_summary=self._eta_summary,
        )

    def snapshot(self) -> TrainingSnapshot:
        with self._lock:
            return self._snapshot_locked()


TRAINING_MANAGER = TrainingManager()


def list_speaker_checkpoints(project_name: str) -> tuple[list[list[str]], list[str]]:
    """List *.speaker.safetensors artifacts for a project with payload shape verification."""
    dirs = get_project_dirs(project_name)
    out_dir = dirs["output_dir"]
    if not out_dir.is_dir():
        return [], []

    files = sorted(
        out_dir.glob(f"*{SPEAKER_INVERSION_SAFETENSORS_SUFFIX}"),
        key=lambda p: (0 if p.name == f"checkpoint_final{SPEAKER_INVERSION_SAFETENSORS_SUFFIX}" else 1, -p.stat().st_mtime),
    )
    rows: list[list[str]] = []
    full_paths: list[str] = []
    for path in files:
        size_kb = f"{path.stat().st_size / 1024.0:.1f} KB"
        mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        try:
            payload = load_speaker_inversion_payload(path)
            emb = payload[SPEAKER_EMBEDDING_KEY]
            shape_str = str(tuple(emb.shape))
            dtype_str = str(emb.dtype).replace("torch.", "")
            status = f"OK ({dtype_str})"
        except Exception as exc:
            shape_str = "-"
            status = f"⚠️ 破損/不正: {exc}"
        resolved_str = str(path.resolve())
        rows.append([path.name, shape_str, size_kb, mtime, status])
        full_paths.append(resolved_str)
    return rows, full_paths


def resolve_project_checkpoint_path(project_name: str, selected_ckpt: str | None) -> str:
    """Resolve either a bare filename or a full path to an existing checkpoint path string."""
    raw = str(selected_ckpt or "").strip()
    if not raw:
        return ""
    candidate = Path(raw)
    if candidate.is_file():
        return str(candidate.resolve())
    in_out_dir = get_project_dirs(project_name)["output_dir"] / raw
    if in_out_dir.is_file():
        return str(in_out_dir.resolve())
    return raw


def synthesize_preview(
    *,
    project_name: str,
    speaker_embed_path: str,
    base_model_source: str,
    text: str,
    caption: str = "",
    model_device: str = "auto",
    model_precision: str = "bf16",
    num_steps: int = 40,
    seed_raw: str = "",
) -> tuple[str | None, str]:
    """Run single-utterance preview synthesis using the generated .speaker.safetensors file."""
    ensure_runtime_env()
    if TRAINING_MANAGER.is_running():
        raise RuntimeError("学習プロセスが実行中のため試聴は実行できません。完了または停止後に実行してください。")

    embed_str = resolve_project_checkpoint_path(project_name, speaker_embed_path)
    if not embed_str or not Path(embed_str).is_file():
        raise FileNotFoundError(f"有効な .speaker.safetensors ファイルを選択してください: {embed_str}")

    if str(text or "").strip() == "":
        raise ValueError("試聴テキストを入力してください。")

    console_log(
        f"[Step4][試聴開始] embed={Path(embed_str).name} / base={base_model_source} / device={model_device} / prec={model_precision} / steps={num_steps}"
    )
    resolved_base = resolve_base_checkpoint_path(base_model_source)
    dev = default_runtime_device() if model_device in ("", "auto") else str(model_device)
    avail_prec = [p for p in list_available_runtime_precisions(dev) if p in ("bf16", "fp32")]
    prec = str(model_precision).lower()
    if prec not in avail_prec:
        prec = avail_prec[0] if avail_prec else "fp32"

    seed_val: int | None = None
    if str(seed_raw or "").strip():
        seed_val = int(str(seed_raw).strip())

    runtime_key = RuntimeKey(
        checkpoint=str(resolved_base),
        model_device=dev,
        codec_repo=DEFAULT_CODEC_REPO,
        model_precision=prec,
        codec_device=dev,
        codec_precision=prec,
        compile_model=False,
        compile_dynamic=False,
    )
    runtime, reloaded = get_cached_runtime(runtime_key)
    logs: list[str] = [f"[Step4][preview] runtime={'reloaded' if reloaded else 'reused'} device={dev} precision={prec}"]
    console_log(logs[0])

    def _preview_log(m: str) -> None:
        logs.append(m)
        console_log(f"[Step4][preview] {m}")

    req = SamplingRequest(
        text=str(text),
        caption=(str(caption).strip() or None),
        ref_embed=embed_str,
        no_ref=False,
        num_candidates=1,
        decode_mode="sequential",
        num_steps=max(1, int(num_steps)),
        seed=seed_val,
        trim_tail=True,
    )
    result = runtime.synthesize(req, log_fn=_preview_log)
    if not result.audios:
        msg = "⚠️ 音声が出力されませんでした。"
        console_log(f"[Step4][ERROR] {msg}")
        return None, "\n".join(logs + [msg])

    dirs = get_project_dirs(project_name)
    dirs["preview_dir"].mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_wav = dirs["preview_dir"] / f"preview_{stamp}.wav"
    save_wav(out_wav, result.audios[0].float(), result.sample_rate)
    done_msg = f"[Step4][試聴完了] ✅ 保存完了: {out_wav}"
    console_log(done_msg)
    logs.append(done_msg)
    return str(out_wav.resolve()), "\n".join(logs)


def available_devices() -> list[str]:
    return list_available_runtime_devices()


def precisions_for_device(device: str) -> list[str]:
    raw = list_available_runtime_precisions(device)
    filtered = [p for p in raw if p in ("bf16", "fp32")]
    return filtered or ["fp32"]


SI_STEP3_CONFIG_KEYS = (
    "base_model_source",
    "config_path",
    "init_embed_path",
    "max_steps",
    "save_every",
    "learning_rate",
    "si_tokens",
    "batch_size",
    "grad_accum",
    "num_workers",
    "train_precision",
    "train_seed",
)

SI_STEP4_CONFIG_KEYS = (
    "preview_preset",
    "preview_text",
    "preview_caption",
    "preview_device",
    "preview_precision",
    "preview_steps",
    "preview_seed",
    "export_pattern",
)


def build_si_defaults(
    *,
    env_info: dict[str, Any] | None = None,
    base_choices: list[str] | None = None,
    dev_choices: list[str] | None = None,
    default_preview_preset: str = DEFAULT_PREVIEW_PRESET_KEY,
    default_preview_text: str = DEFAULT_PREVIEW_TEXT_VALUE,
) -> dict[str, Any]:
    """Build hardware-aware default settings dictionary for Speaker Inversion UI."""
    info = env_info if env_info is not None else inspect_environment()
    bases = base_choices if base_choices is not None else discover_local_base_checkpoints()
    devs = dev_choices if dev_choices is not None else available_devices()
    default_base = bases[0] if bases else DEFAULT_BASE_MODEL_REPO
    default_prec = "bf16" if bool(info.get("bf16_ok", False)) else "fp32"
    default_dev = default_runtime_device()
    if devs and default_dev not in devs:
        default_dev = devs[0]
    dev_precs = precisions_for_device(default_dev)
    preview_prec = default_prec if default_prec in dev_precs else dev_precs[0]
    rel_cfg = str(DEFAULT_SI_CONFIG_PATH.relative_to(REPO_ROOT).as_posix())
    return {
        "project_name": "default_speaker",
        "folder_input": "",
        "use_loudness_norm": bool(info.get("audiotools_ok", False)),
        "base_model_source": default_base,
        "config_path": rel_cfg,
        "init_embed_path": "",
        "max_steps": 3000,
        "save_every": 250,
        "learning_rate": 0.01,
        "si_tokens": 16,
        "batch_size": 4,
        "grad_accum": 2,
        "num_workers": 0,
        "train_precision": default_prec,
        "train_seed": 0,
        "preview_preset": default_preview_preset,
        "preview_text": default_preview_text,
        "preview_caption": "",
        "preview_device": default_dev,
        "preview_precision": preview_prec,
        "preview_steps": 40,
        "preview_seed": "42",
        "export_pattern": DEFAULT_EXPORT_PATTERN,
    }


def _safe_int(val: Any, default: int, *, min_val: int | None = None) -> int:
    try:
        parsed = int(float(val))
    except (TypeError, ValueError):
        return default
    if min_val is not None and parsed < min_val:
        return default
    return parsed


def _safe_float(val: Any, default: float, *, min_exclusive: float | None = None) -> float:
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(parsed):
        return default
    if min_exclusive is not None and parsed <= min_exclusive:
        return default
    return parsed


def _coerce_si_saved_values(
    raw_saved: dict[str, Any] | None,
    defaults: dict[str, Any],
    *,
    env_info: dict[str, Any],
    dev_choices: list[str],
    preview_presets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Sanitize persisted settings and safely fall back on missing files or hardware shifts."""
    src = dict(raw_saved) if isinstance(raw_saved, dict) else {}
    out = dict(defaults)

    proj = str(src.get("project_name", "")).strip()
    if proj:
        out["project_name"] = proj

    if "folder_input" in src and src["folder_input"] is not None:
        out["folder_input"] = str(src["folder_input"])

    if "use_loudness_norm" in src:
        out["use_loudness_norm"] = bool(src["use_loudness_norm"])
    if not bool(env_info.get("audiotools_ok", False)):
        out["use_loudness_norm"] = False

    base_raw = str(src.get("base_model_source", "")).strip()
    if base_raw:
        base_cand = Path(base_raw)
        if base_cand.suffix.lower() in {".safetensors", ".pt"}:
            abs_cand = base_cand if base_cand.is_absolute() else (REPO_ROOT / base_cand)
            if abs_cand.is_file():
                out["base_model_source"] = base_raw
        else:
            out["base_model_source"] = base_raw

    cfg_raw = str(src.get("config_path", "")).strip()
    if cfg_raw:
        out["config_path"] = cfg_raw

    if "init_embed_path" in src and src["init_embed_path"] is not None:
        out["init_embed_path"] = str(src["init_embed_path"]).strip()

    out["max_steps"] = _safe_int(src.get("max_steps"), int(defaults["max_steps"]), min_val=1)
    out["save_every"] = _safe_int(src.get("save_every"), int(defaults["save_every"]), min_val=1)
    out["learning_rate"] = _safe_float(src.get("learning_rate"), float(defaults["learning_rate"]), min_exclusive=0.0)
    out["si_tokens"] = _safe_int(src.get("si_tokens"), int(defaults["si_tokens"]), min_val=1)
    out["batch_size"] = _safe_int(src.get("batch_size"), int(defaults["batch_size"]), min_val=1)
    out["grad_accum"] = _safe_int(src.get("grad_accum"), int(defaults["grad_accum"]), min_val=1)
    out["num_workers"] = _safe_int(src.get("num_workers"), int(defaults["num_workers"]), min_val=0)
    out["train_seed"] = _safe_int(src.get("train_seed"), int(defaults["train_seed"]))

    train_prec = str(src.get("train_precision", "")).strip()
    if train_prec in ("bf16", "fp32"):
        if train_prec == "bf16" and not bool(env_info.get("bf16_ok", False)):
            out["train_precision"] = "fp32"
        else:
            out["train_precision"] = train_prec

    preset = str(src.get("preview_preset", "")).strip()
    allowed_presets = set(ALL_PREVIEW_PRESET_KEYS)
    if preview_presets:
        allowed_presets.update(preview_presets.keys())
    if preset in allowed_presets:
        out["preview_preset"] = preset

    preview_txt = str(src.get("preview_text", ""))
    if preview_txt.strip():
        out["preview_text"] = preview_txt

    if "preview_caption" in src and src["preview_caption"] is not None:
        out["preview_caption"] = str(src["preview_caption"])

    p_dev = str(src.get("preview_device", "")).strip()
    if p_dev and (not dev_choices or p_dev in dev_choices):
        out["preview_device"] = p_dev

    allowed_p_precs = precisions_for_device(out["preview_device"])
    p_prec = str(src.get("preview_precision", "")).strip()
    if p_prec in allowed_p_precs:
        out["preview_precision"] = p_prec
    elif out["preview_precision"] not in allowed_p_precs:
        out["preview_precision"] = allowed_p_precs[0]

    out["preview_steps"] = _safe_int(src.get("preview_steps"), int(defaults["preview_steps"]), min_val=1)
    if "preview_seed" in src and src["preview_seed"] is not None:
        out["preview_seed"] = str(src["preview_seed"])

    exp_pat = str(src.get("export_pattern", "")).strip()
    if exp_pat:
        out["export_pattern"] = exp_pat

    return out


def _write_si_config(config_data: dict[str, Any]) -> None:
    SI_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    SI_CONFIG_PATH.write_text(
        json.dumps(config_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def is_custom_preview_preset(preset_name: str | None) -> bool:
    return str(preset_name or "").strip() in CUSTOM_PREVIEW_PRESET_KEYS


def build_default_custom_preview_presets() -> dict[str, str]:
    return {key: "" for key in CUSTOM_PREVIEW_PRESET_KEYS}


def _coerce_custom_preview_presets(raw_custom: Any) -> dict[str, str]:
    custom = build_default_custom_preview_presets()
    if not isinstance(raw_custom, dict):
        return custom
    for key in CUSTOM_PREVIEW_PRESET_KEYS:
        val = raw_custom.get(key)
        if val is not None:
            custom[key] = str(val)
    return custom


def resolve_preview_preset_text(
    preset_name: str | None,
    custom_presets: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """Return (preset_text, is_custom). Built-in 4 presets are always read-only constants."""
    key = str(preset_name or "").strip()
    if key in BUILTIN_PREVIEW_TEXT_PRESETS:
        return BUILTIN_PREVIEW_TEXT_PRESETS[key], False
    if key in CUSTOM_PREVIEW_PRESET_KEYS:
        val = ""
        if isinstance(custom_presets, dict):
            raw = custom_presets.get(key, "")
            if raw is not None:
                val = str(raw)
        return val, True
    return BUILTIN_PREVIEW_TEXT_PRESETS[DEFAULT_PREVIEW_PRESET_KEY], False


def load_si_config(
    *,
    env_info: dict[str, Any] | None = None,
    base_choices: list[str] | None = None,
    dev_choices: list[str] | None = None,
    preview_presets: dict[str, str] | None = None,
    default_preview_preset: str = DEFAULT_PREVIEW_PRESET_KEY,
    default_preview_text: str = DEFAULT_PREVIEW_TEXT_VALUE,
) -> dict[str, dict[str, Any]]:
    """Load Speaker Inversion config (defaults + saved + custom_preview_presets), creating file on first run."""
    info = env_info if env_info is not None else inspect_environment()
    bases = base_choices if base_choices is not None else discover_local_base_checkpoints()
    devs = dev_choices if dev_choices is not None else available_devices()
    defaults = build_si_defaults(
        env_info=info,
        base_choices=bases,
        dev_choices=devs,
        default_preview_preset=default_preview_preset,
        default_preview_text=default_preview_text,
    )

    raw_data: dict[str, Any] | None = None
    needs_write = False
    if SI_CONFIG_PATH.is_file():
        try:
            loaded = json.loads(SI_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_data = loaded
            else:
                needs_write = True
        except Exception as exc:
            console_log(f"[Config][WARN] speaker_inversion_config.json の読込に失敗したため初期化します: {exc}")
            needs_write = True
    else:
        needs_write = True

    raw_saved = raw_data.get("saved") if isinstance(raw_data, dict) else None
    if not isinstance(raw_saved, dict):
        needs_write = True
    elif set(defaults.keys()) - set(raw_saved.keys()):
        needs_write = True

    raw_custom = raw_data.get("custom_preview_presets") if isinstance(raw_data, dict) else None
    if not isinstance(raw_custom, dict):
        needs_write = True
    elif set(CUSTOM_PREVIEW_PRESET_KEYS) - set(raw_custom.keys()):
        needs_write = True

    saved = _coerce_si_saved_values(
        raw_saved,
        defaults,
        env_info=info,
        dev_choices=devs,
        preview_presets=preview_presets,
    )
    custom_preview_presets = _coerce_custom_preview_presets(raw_custom)
    config_data: dict[str, dict[str, Any]] = {
        "defaults": defaults,
        "saved": saved,
        "custom_preview_presets": custom_preview_presets,
    }
    if needs_write or (isinstance(raw_data, dict) and raw_data.get("defaults") != defaults):
        _write_si_config(config_data)
        if not raw_data:
            console_log(f"[Config] 設定ファイルを新規作成しました: {SI_CONFIG_PATH}")
    return config_data


def save_si_saved_config(
    updates: dict[str, Any],
    *,
    preview_presets: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Persist partial setting updates into speaker_inversion_config.json['saved']."""
    info = inspect_environment()
    bases = discover_local_base_checkpoints()
    devs = available_devices()
    cfg = load_si_config(
        env_info=info,
        base_choices=bases,
        dev_choices=devs,
        preview_presets=preview_presets,
    )
    merged = dict(cfg["saved"])
    merged.update(updates)
    cfg["saved"] = _coerce_si_saved_values(
        merged,
        cfg["defaults"],
        env_info=info,
        dev_choices=devs,
        preview_presets=preview_presets,
    )
    _write_si_config(cfg)
    return cfg


def save_custom_preview_preset(preset_name: str, text: str) -> dict[str, dict[str, Any]]:
    """Save text into a custom preset slot (1..5), strictly blocking built-in preset overwrites."""
    key = str(preset_name or "").strip()
    if key not in CUSTOM_PREVIEW_PRESET_KEYS:
        raise ValueError(f"既存の標準プリセットは上書きできません。カスタム枠を選択してください: {preset_name}")

    cfg = load_si_config()
    text_val = str(text if text is not None else "")
    custom_map = _coerce_custom_preview_presets(cfg.get("custom_preview_presets"))
    custom_map[key] = text_val
    cfg["custom_preview_presets"] = custom_map
    cfg["saved"]["preview_preset"] = key
    if text_val.strip():
        cfg["saved"]["preview_text"] = text_val
    _write_si_config(cfg)
    console_log(f"[Step4][プリセット保存] {key} を保存しました（{len(text_val)} 文字）。")
    return cfg


def reset_si_config_section(
    section: str = "all",
    *,
    preview_presets: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Reset 'all', 'step3', or 'step4' keys in 'saved' back to 'defaults' while keeping custom presets."""
    cfg = load_si_config(preview_presets=preview_presets)
    defaults = cfg["defaults"]
    saved = dict(cfg["saved"])
    custom_map = _coerce_custom_preview_presets(cfg.get("custom_preview_presets"))
    if section == "all":
        saved = dict(defaults)
    elif section == "step3":
        for key in SI_STEP3_CONFIG_KEYS:
            saved[key] = defaults[key]
    elif section == "step4":
        for key in SI_STEP4_CONFIG_KEYS:
            saved[key] = defaults[key]
    else:
        raise ValueError(f"Unknown reset section: {section}")

    updated: dict[str, dict[str, Any]] = {
        "defaults": defaults,
        "saved": saved,
        "custom_preview_presets": custom_map,
    }
    _write_si_config(updated)
    console_log(f"[Config] 設定を初期値へ復元しました (section={section}): {SI_CONFIG_PATH}")
    return updated


def _extract_ckpt_stem_and_step(selected_ckpt: str | None) -> tuple[str, str]:
    raw_name = Path(str(selected_ckpt or "").strip()).name
    if not raw_name:
        return "", ""
    if raw_name.endswith(SPEAKER_INVERSION_SAFETENSORS_SUFFIX):
        stem = raw_name[: -len(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)]
    else:
        stem = Path(raw_name).stem
    step_match = re.fullmatch(r"checkpoint_(\d+)", stem)
    if step_match:
        step_label = step_match.group(1)
    elif stem == "checkpoint_final":
        step_label = "final"
    else:
        step_label = stem
    return stem, step_label


def _sanitize_export_segment(segment: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", segment).strip(" .")
    if not cleaned:
        raise ValueError(f"無効なパスセグメントが含まれています: {segment!r}")
    return cleaned


def resolve_export_speaker_path(
    project_name: str,
    selected_ckpt: str | None,
    pattern: str | None,
    *,
    now: datetime | None = None,
) -> Path:
    """Resolve and validate a named export destination strictly under models/speakers/."""
    ckpt_stem, step_label = _extract_ckpt_stem_and_step(selected_ckpt)
    if not ckpt_stem:
        raise ValueError("エクスポート対象のチェックポイントを選択してください。")

    safe_speaker = get_project_dirs(project_name)["output_dir"].name
    dt = now or datetime.now()
    token_map = {
        "話者名": safe_speaker,
        "speaker": safe_speaker,
        "project": safe_speaker,
        "date": dt.strftime("%Y-%m-%d"),
        "time": dt.strftime("%H%M%S"),
        "step": step_label,
        "ckpt": ckpt_stem,
    }
    raw_pattern = str(pattern or "").strip() or DEFAULT_EXPORT_PATTERN
    expanded = re.sub(
        r"[%％](話者名|speaker|project|date|time|step|ckpt)[%％]",
        lambda m: token_map[m.group(1)],
        raw_pattern,
    )

    if "\x00" in expanded:
        raise ValueError("パスに不正な文字が含まれています。")
    norm_rel = expanded.replace("\\", "/").strip()
    if re.match(r"^[A-Za-z]:", norm_rel) or norm_rel.startswith("//"):
        raise ValueError("絶対パスやドライブレターは指定できません（models/speakers/ 以下の相対パターンを指定してください）。")

    raw_parts = [p for p in norm_rel.lstrip("/").split("/") if p not in ("", ".")]
    if not raw_parts:
        raise ValueError("保存先ファイル名パターンが空です。")
    if any(p == ".." for p in raw_parts):
        raise ValueError("上位ディレクトリ参照（..）はセキュリティ上使用できません。")

    clean_parts = [_sanitize_export_segment(p) for p in raw_parts]
    filename = clean_parts[-1]
    if filename.endswith(SPEAKER_INVERSION_SAFETENSORS_SUFFIX):
        pass
    elif filename.lower().endswith(".safetensors"):
        stem_part = filename[: -len(".safetensors")].rstrip(" .")
        if not stem_part:
            raise ValueError("保存先ファイル名が空です。")
        filename = f"{stem_part}{SPEAKER_INVERSION_SAFETENSORS_SUFFIX}"
    else:
        filename = f"{filename}{SPEAKER_INVERSION_SAFETENSORS_SUFFIX}"
    clean_parts[-1] = filename

    base_resolved = EXPORT_SPEAKERS_BASE_DIR.resolve()
    target = (base_resolved / Path(*clean_parts)).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError(f"保存先が models/speakers/ の外に出ています: {target}")
    return target


def preview_export_speaker_path(
    project_name: str,
    selected_ckpt: str | None,
    pattern: str | None,
) -> str:
    """Return relative preview path under models/speakers/ or an inline error hint."""
    try:
        target = resolve_export_speaker_path(project_name, selected_ckpt, pattern)
        return target.relative_to(REPO_ROOT).as_posix()
    except Exception as exc:
        return f"⚠️ {exc}"


def export_named_speaker_checkpoint(
    project_name: str,
    selected_ckpt: str | None,
    pattern: str | None,
) -> tuple[str, str]:
    """Validate, copy, and re-verify selected .speaker.safetensors into models/speakers/<pattern>."""
    src_str = resolve_project_checkpoint_path(project_name, selected_ckpt)
    if not src_str or not Path(src_str).is_file():
        raise FileNotFoundError(f"コピー元の .speaker.safetensors が見つかりません: {src_str}")

    src_path = Path(src_str).resolve()
    payload = load_speaker_inversion_payload(src_path)
    emb = payload[SPEAKER_EMBEDDING_KEY]

    target_path = resolve_export_speaker_path(project_name, src_path.name, pattern)
    already_exists = target_path.is_file()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    save_speaker_inversion_safetensors(target_path, payload, dtype=emb.dtype)

    verified = load_speaker_inversion_payload(target_path)
    v_emb = verified[SPEAKER_EMBEDDING_KEY]
    size_kb = float(target_path.stat().st_size) / 1024.0
    action_label = "上書き保存" if already_exists else "保存"
    msg = (
        f"[Step4][固有名保存] ✅ {action_label}完了: {target_path}\n"
        f"  元ファイル: {src_path.name} / shape={tuple(v_emb.shape)} / dtype={str(v_emb.dtype).replace('torch.', '')} / size={size_kb:.1f} KB"
    )
    console_log(msg)
    return str(target_path), msg
