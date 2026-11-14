"""
Irodori-TTS Enhanced: Audio Processor (audio_processor.py)
音声の秒数計測、無音トリミング、語尾フェードアウト付与、無音パディング付与、複数行WAV結合を担う独立モジュール。
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import torch

try:
    import soundfile as sf
except ImportError:
    sf = None


def get_audio_duration(file_path: Union[str, Path]) -> float:
    """音声ファイルの秒数を高速・安全に取得する"""
    file_path_str = str(file_path)
    try:
        if sf is not None:
            info = sf.info(file_path_str)
            return float(info.duration)
    except Exception:
        pass
    try:
        import wave
        with wave.open(file_path_str, "rb") as wf:
            return float(wf.getnframes()) / float(wf.getframerate())
    except Exception:
        pass
    return 0.0


def trim_silence(
    audio_tensor: torch.Tensor,
    threshold: float = 0.001,
    margin_ms: float = 20.0,
    sample_rate: int = 44100,
) -> torch.Tensor:
    """元音声の最初と最後にある無音区間（ノイズ閾値以下）をトリミングし、前後境界の余白に微小フェードイン・フェードアウトを付与する"""
    if threshold <= 0:
        return audio_tensor

    abs_audio = torch.abs(audio_tensor)
    if abs_audio.ndim > 1:
        mask = torch.any(abs_audio > threshold, dim=0)
    else:
        mask = abs_audio > threshold

    nonzero = torch.nonzero(mask)
    if len(nonzero) == 0:
        return audio_tensor

    orig_start = int(nonzero[0].item())
    orig_end = int(nonzero[-1].item()) + 1

    margin_samples = int(sample_rate * margin_ms / 1000)
    total_len = audio_tensor.shape[-1]
    start_idx = max(0, orig_start - margin_samples)
    end_idx = min(total_len, orig_end + margin_samples)

    if audio_tensor.ndim > 1:
        result = audio_tensor[:, start_idx:end_idx].clone()
    else:
        result = audio_tensor[start_idx:end_idx].clone()

    # トリム境界の頭部フェードイン
    front_fade_len = orig_start - start_idx
    if front_fade_len > 0:
        fade_in = torch.linspace(0.0, 1.0, front_fade_len, device=result.device, dtype=result.dtype)
        if result.ndim > 1:
            result[:, :front_fade_len] *= fade_in
        else:
            result[:front_fade_len] *= fade_in

    # トリム境界の尾部フェードアウト
    back_fade_len = end_idx - orig_end
    if back_fade_len > 0:
        fade_out = torch.linspace(1.0, 0.0, back_fade_len, device=result.device, dtype=result.dtype)
        if result.ndim > 1:
            result[:, -back_fade_len:] *= fade_out
        else:
            result[-back_fade_len:] *= fade_out

    return result


def apply_tail_fade(
    audio_tensor: torch.Tensor,
    fade_sec: float = 0.25,
    sample_rate: int = 44100,
) -> torch.Tensor:
    """トリミング済み音声の末尾（語尾）に指定秒数のコサイン（S字）フェードアウトを適用する"""
    if fade_sec <= 0:
        return audio_tensor
    total_len = audio_tensor.shape[-1]
    fade_samples = int(float(fade_sec) * sample_rate)
    if fade_samples <= 0 or total_len <= 0:
        return audio_tensor
    fade_len = min(fade_samples, total_len)
    result = audio_tensor.clone()
    t = torch.linspace(0.0, torch.pi, fade_len, device=result.device, dtype=result.dtype)
    fade_window = 0.5 * (1.0 + torch.cos(t))
    if result.ndim > 1:
        result[:, -fade_len:] *= fade_window
    else:
        result[-fade_len:] *= fade_window
    return result


def pad_silence(
    audio_tensor: torch.Tensor,
    pad_front_sec: float = 0.0,
    pad_back_sec: float = 0.0,
    sample_rate: int = 44100,
) -> torch.Tensor:
    """トリミング済み音声の前後に指定秒数の無音を追加する"""
    padded = audio_tensor.float()
    num_front_frames = int(float(pad_front_sec) * sample_rate) if pad_front_sec > 0 else 0
    num_back_frames = int(float(pad_back_sec) * sample_rate) if pad_back_sec > 0 else 0

    if num_front_frames > 0:
        front_silence = torch.zeros(padded.shape[0], num_front_frames, dtype=padded.dtype, device=padded.device)
        padded = torch.cat([front_silence, padded], dim=1)
    if num_back_frames > 0:
        back_silence = torch.zeros(padded.shape[0], num_back_frames, dtype=padded.dtype, device=padded.device)
        padded = torch.cat([padded, back_silence], dim=1)

    return padded


def merge_audio_candidates(
    audio_list: List[torch.Tensor],
    sample_rate: int,
    front_silence_sec: float = 0.0,
    interval_silence_sec: float = 0.0,
    back_silence_sec: float = 0.0,
    output_path: Optional[Path] = None,
) -> Optional[str]:
    """複数行のトリミング済み音声を先頭・行間・末尾無音を挟んで結合し、WAV保存する"""
    if len(audio_list) <= 1 or output_path is None:
        return None

    try:
        audio_data_list = []
        front_frames = int(float(front_silence_sec) * sample_rate) if front_silence_sec > 0 else 0
        interval_frames = int(float(interval_silence_sec) * sample_rate) if interval_silence_sec > 0 else 0
        back_frames = int(float(back_silence_sec) * sample_rate) if back_silence_sec > 0 else 0

        for idx, trimmed_audio in enumerate(audio_list):
            audio_cpu = trimmed_audio.detach().to(device="cpu", dtype=torch.float32)
            data = audio_cpu.squeeze(0).numpy() if audio_cpu.shape[0] == 1 else audio_cpu.T.numpy()

            # 1番目の音声の先頭にマージ先頭無音
            if idx == 0 and front_frames > 0:
                front_silence = np.zeros(front_frames, dtype=data.dtype) if data.ndim == 1 else np.zeros((front_frames, data.shape[1]), dtype=data.dtype)
                audio_data_list.append(front_silence)

            # 中間の繋ぎ目にマージ中間無音
            if idx > 0 and interval_frames > 0:
                silence_arr = np.zeros(interval_frames, dtype=data.dtype) if data.ndim == 1 else np.zeros((interval_frames, data.shape[1]), dtype=data.dtype)
                audio_data_list.append(silence_arr)

            audio_data_list.append(data)

            # 最後の音声の末尾にマージ末尾無音
            if idx == len(audio_list) - 1 and back_frames > 0:
                back_silence = np.zeros(back_frames, dtype=data.dtype) if data.ndim == 1 else np.zeros((back_frames, data.shape[1]), dtype=data.dtype)
                audio_data_list.append(back_silence)

        merged_data = np.concatenate(audio_data_list)

        if sf is not None:
            sf.write(output_path, merged_data, sample_rate)
        else:
            import torchaudio
            merged_tensor = torch.from_numpy(merged_data)
            if merged_tensor.ndim == 1:
                merged_tensor = merged_tensor.unsqueeze(0)
            else:
                merged_tensor = merged_tensor.T
            torchaudio.save(str(output_path), merged_tensor, sample_rate)

        return str(output_path)
    except Exception as e:
        print(f"[AudioProcessor ERROR] WAV結合に失敗しました: {e}")
        return None
