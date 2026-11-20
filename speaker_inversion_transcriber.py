from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

DEFAULT_WHISPER_MODEL_ID = "litagin/anime-whisper"
WHISPER_SAMPLE_RATE = 16000
MAX_WHISPER_CHUNK_SECONDS = 30.0
MIN_TAIL_CHUNK_SECONDS = 0.05

logger = logging.getLogger(__name__)


def resolve_torch_device(device: str = "auto") -> str:
    requested = str(device).strip().lower()
    if requested in ("", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA device %r requested but unavailable; falling back to CPU.", device)
        return "cpu"
    return requested


def load_audio_mono_16k(audio_path: str | Path) -> tuple[np.ndarray, float]:
    """Read an audio file via soundfile and convert it to mono float32 at 16 kHz."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if data.size == 0 or sample_rate <= 0:
        return np.zeros((0,), dtype=np.float32), 0.0

    mono = data.mean(axis=1).astype(np.float32, copy=False)
    duration_sec = float(mono.shape[0]) / float(sample_rate)

    if int(sample_rate) != WHISPER_SAMPLE_RATE:
        waveform = torch.from_numpy(np.ascontiguousarray(mono)).unsqueeze(0)
        resampled = torchaudio.functional.resample(
            waveform,
            orig_freq=int(sample_rate),
            new_freq=WHISPER_SAMPLE_RATE,
        )
        mono = resampled.squeeze(0).cpu().numpy().astype(np.float32, copy=False)

    return np.ascontiguousarray(mono, dtype=np.float32), duration_sec


def split_audio_chunks(
    samples: np.ndarray,
    *,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    chunk_seconds: float = MAX_WHISPER_CHUNK_SECONDS,
) -> list[np.ndarray]:
    """Split a mono waveform into sequential chunks within Whisper's 30-second window."""
    if samples.size == 0:
        return []
    max_samples = max(1, int(round(float(chunk_seconds) * float(sample_rate))))
    min_tail_samples = max(1, int(round(MIN_TAIL_CHUNK_SECONDS * float(sample_rate))))
    if samples.shape[0] <= max_samples:
        return [samples]

    chunks: list[np.ndarray] = []
    for start in range(0, samples.shape[0], max_samples):
        piece = samples[start : start + max_samples]
        if start > 0 and piece.shape[0] < min_tail_samples:
            continue
        chunks.append(piece)
    return chunks


class AnimeWhisperTranscriber:
    """
    Direct transformers transcriber for litagin/anime-whisper.
    Avoids transformers.pipeline to eliminate runtime torchcodec dependency on Windows.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_WHISPER_MODEL_ID,
        *,
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.model_id = str(model_id).strip() or DEFAULT_WHISPER_MODEL_ID
        self.device = resolve_torch_device(device)
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.local_files_only = bool(local_files_only)
        self.processor = None
        self.model = None

    @property
    def is_loaded(self) -> bool:
        return self.processor is not None and self.model is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        # Prefer cached local snapshot first to minimize unnecessary Hub traffic.
        load_attempts = [True] if self.local_files_only else [True, False]
        last_exc: Exception | None = None
        for offline_only in load_attempts:
            try:
                processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    local_files_only=offline_only,
                )
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self.model_id,
                    dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=offline_only,
                )
                model.to(self.device)
                model.eval()
                self.processor = processor
                self.model = model
                return
            except Exception as exc:
                last_exc = exc
                continue
        raise RuntimeError(
            f"Failed to load Whisper model {self.model_id!r} (local_files_only={self.local_files_only})."
        ) from last_exc

    def transcribe_array(self, audio_16k: np.ndarray, *, max_new_tokens: int = 256) -> str:
        if not self.is_loaded:
            self.load()
        assert self.processor is not None and self.model is not None

        chunks = split_audio_chunks(audio_16k)
        if not chunks:
            return ""

        parts: list[str] = []
        with torch.inference_mode():
            for chunk in chunks:
                inputs = self.processor(
                    chunk,
                    sampling_rate=WHISPER_SAMPLE_RATE,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                input_features = inputs["input_features"].to(device=self.device, dtype=self.dtype)
                gen_inputs: dict[str, torch.Tensor] = {"input_features": input_features}
                if "attention_mask" in inputs and inputs["attention_mask"] is not None:
                    gen_inputs["attention_mask"] = inputs["attention_mask"].to(device=self.device)

                # Per litagin/anime-whisper model card: avoid initial_prompt and disable repeat ngram blocks.
                predicted_ids = self.model.generate(
                    **gen_inputs,
                    language="japanese",
                    task="transcribe",
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    num_beams=1,
                    no_repeat_ngram_size=0,
                )
                text = self.processor.batch_decode(
                    predicted_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()
                if text:
                    parts.append(text)
        return " ".join(parts).strip()

    def transcribe_file(self, audio_path: str | Path, *, max_new_tokens: int = 256) -> str:
        audio_16k, _ = load_audio_mono_16k(audio_path)
        return self.transcribe_array(audio_16k, max_new_tokens=max_new_tokens)

    def unload(self) -> None:
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def transcribe_files(
    audio_paths: list[str | Path],
    *,
    model_id: str = DEFAULT_WHISPER_MODEL_ID,
    device: str = "auto",
    local_files_only: bool = False,
    max_new_tokens: int = 256,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[list[str], list[str]]:
    """
    Transcribe a list of audio files and always unload the Whisper model afterward to free VRAM.
    Returns (transcripts, status_logs).
    """
    logs: list[str] = []
    results: list[str] = ["" for _ in audio_paths]
    if not audio_paths:
        return results, logs

    transcriber = AnimeWhisperTranscriber(
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )
    ok_count = 0
    err_count = 0
    try:
        total = len(audio_paths)
        load_msg = f"[Step1][文字起こし] モデル読込中: {transcriber.model_id} on {transcriber.device} ({transcriber.dtype})..."
        print(load_msg, flush=True)
        logs.append(load_msg)
        if progress_cb is not None:
            progress_cb(0, total, "Whisper モデル読込中...")
        transcriber.load()
        ready_msg = f"[Step1][文字起こし] モデル読込完了。全 {total} 件を処理開始します。"
        print(ready_msg, flush=True)
        logs.append(ready_msg)

        for idx, audio_path in enumerate(audio_paths):
            path_obj = Path(audio_path)
            if progress_cb is not None:
                progress_cb(idx, total, path_obj.name)
            start_msg = f"[Step1][文字起こし ({idx + 1}/{total})] 処理中: {path_obj.name}"
            print(start_msg, flush=True)
            try:
                text = transcriber.transcribe_file(path_obj, max_new_tokens=max_new_tokens)
                results[idx] = text
                ok_count += 1
                done_msg = f"[Step1][文字起こし ({idx + 1}/{total})] 完了: {path_obj.name} -> {text}"
                print(done_msg, flush=True)
                logs.append(done_msg)
            except Exception as exc:
                results[idx] = ""
                err_count += 1
                err_msg = f"[Step1][文字起こし][ERROR] ({idx + 1}/{total}) {path_obj.name}: {exc}"
                print(err_msg, flush=True)
                logs.append(err_msg)
        if progress_cb is not None:
            progress_cb(total, total, "完了")
        summary_msg = f"[Step1][文字起こし完了] 成功 {ok_count}/{total} 件 / エラー {err_count} 件"
        print(summary_msg, flush=True)
        logs.append(summary_msg)
    finally:
        transcriber.unload()
        unload_msg = "[Step1][文字起こし] Whisper モデル解放・VRAM クリア完了。"
        print(unload_msg, flush=True)
        logs.append(unload_msg)
    return results, logs
