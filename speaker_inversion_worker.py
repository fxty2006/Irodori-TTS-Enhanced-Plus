from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROGRESS_PREFIX = "__SI_PROGRESS__ "


def _configure_stdio_and_env() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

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


def _emit_progress(payload: dict[str, Any]) -> None:
    print(f"{PROGRESS_PREFIX}{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_transcribe(request_data: dict[str, Any], result_path: Path) -> int:
    try:
        from speaker_inversion_transcriber import DEFAULT_WHISPER_MODEL_ID, transcribe_files

        audio_paths = [Path(p) for p in request_data.get("audio_paths", [])]
        model_id = str(request_data.get("model_id") or DEFAULT_WHISPER_MODEL_ID)
        device = str(request_data.get("device") or "auto")
        local_files_only = bool(request_data.get("local_files_only", False))
        max_new_tokens = int(request_data.get("max_new_tokens", 256))

        def _pcb(done: int, total: int, label: str) -> None:
            _emit_progress({"done": int(done), "total": int(total), "label": str(label)})

        transcripts, logs = transcribe_files(
            audio_paths,
            model_id=model_id,
            device=device,
            local_files_only=local_files_only,
            max_new_tokens=max_new_tokens,
            progress_cb=_pcb,
        )
        _write_json(
            result_path,
            {
                "ok": True,
                "transcripts": transcripts,
                "logs": logs,
            },
        )
        return 0
    except Exception as exc:
        print(f"[Worker][transcribe][ERROR] {exc}", flush=True)
        _write_json(result_path, {"ok": False, "error": str(exc)})
        return 1


def _run_prepare_latents(request_data: dict[str, Any], result_path: Path) -> int:
    import gc

    import numpy as np
    import soundfile as sf
    import torch

    from irodori_tts.codec import DACVAECodec

    codec: DACVAECodec | None = None
    latent_btd: torch.Tensor | None = None
    wav: torch.Tensor | None = None
    try:
        codec_repo = str(request_data["codec_repo"])
        device = str(request_data["device"])
        norm_db_raw = request_data.get("norm_db")
        norm_db = None if norm_db_raw is None else float(norm_db_raw)
        latents_dir = Path(str(request_data["latents_dir"]))
        manifest_jsonl = Path(str(request_data["manifest_jsonl"]))
        items = list(request_data.get("items", []))
        latents_dir.mkdir(parents=True, exist_ok=True)
        manifest_jsonl.parent.mkdir(parents=True, exist_ok=True)

        print(f"[Step2][Codec読込中] {codec_repo} (device={device})...", flush=True)
        _emit_progress({"ratio": 0.15, "desc": "DACVAECodec モデル読込中..."})

        codec = DACVAECodec.load(
            repo_id=codec_repo,
            device=device,
            deterministic_encode=True,
            deterministic_decode=True,
            normalize_db=norm_db,
        )
        print("[Step2][Codec読込完了] 音声の Latent エンコードを開始します。", flush=True)

        manifest_records: list[dict[str, Any]] = []
        encode_logs: list[str] = []
        total = len(items)

        for pos, item in enumerate(items):
            idx = int(item["idx"])
            audio_path = Path(str(item["audio_path"]))
            norm_text = str(item["norm_text"])
            ratio = 0.15 + 0.80 * (float(pos) / float(max(1, total)))
            _emit_progress({"ratio": ratio, "desc": f"Latent生成 ({idx}/{total}): {audio_path.name}"})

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
            print(f"[Step2][Latent生成] {step_line.strip()}", flush=True)
            encode_logs.append(step_line)

        with manifest_jsonl.open("w", encoding="utf-8") as mf_out:
            for rec in manifest_records:
                mf_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

        _emit_progress({"ratio": 1.0, "desc": "前処理完了"})
        _write_json(
            result_path,
            {
                "ok": True,
                "count": len(manifest_records),
                "encode_logs": encode_logs,
            },
        )
        return 0
    except Exception as exc:
        print(f"[Worker][prepare_latents][ERROR] {exc}", flush=True)
        _write_json(result_path, {"ok": False, "error": str(exc)})
        return 1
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


def main() -> int:
    _configure_stdio_and_env()
    parser = argparse.ArgumentParser(description="Subprocess GPU worker for Irodori-TTS Speaker Inversion")
    parser.add_argument("task", choices=["transcribe", "prepare_latents"])
    parser.add_argument("--request", required=True, help="Path to UTF-8 request JSON file")
    parser.add_argument("--result", required=True, help="Path to UTF-8 result JSON file")
    args = parser.parse_args()

    req_path = Path(args.request)
    res_path = Path(args.result)
    request_data = json.loads(req_path.read_text(encoding="utf-8"))

    if args.task == "transcribe":
        return _run_transcribe(request_data, res_path)
    return _run_prepare_latents(request_data, res_path)


if __name__ == "__main__":
    raise SystemExit(main())
