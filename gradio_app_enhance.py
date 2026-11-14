#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from irodori_tts.gradio_emoji_palette import EMOJI_PALETTE_CSS, build_emoji_palette

# --- soundfileのインポートとチェック ---
try:
    import soundfile as sf
except ImportError:
    sf = None
    print("--- [SYSTEM CHECK] ---")
    print("Warning: 'soundfile' library not found. WAV merging will be skipped.")
    print("Please install it using: uv pip install soundfile")
    print("----------------------\n")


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
from irodori_tts.speaker_inversion import is_speaker_inversion_safetensors_path

# --- 設定管理モジュール（config_manager.py）からのインポート ---
from config_manager import (
    load_defaults as _load_defaults,
    load_saved_config as _load_saved_config,
    save_config as _save_config,
    CONFIG_PATH,
    SYSTEM_DEFAULT_CONFIG,
)
_load_config = _load_saved_config  # 後方互換用エイリアス


# --- 音声処理モジュール（audio_processor.py）からのインポート ---
from audio_processor import (
    get_audio_duration as _get_audio_duration,
    trim_silence as _trim_silence,
    apply_tail_fade as _apply_tail_fade,
    pad_silence as _pad_silence,
    merge_audio_candidates as _merge_audio_candidates,
)
# --- LLM通信モジュール（llm_client.py）からのインポート ---
from llm_client import (
    add_emojis as _llm_add_emojis,
    get_gemini_models as _llm_get_gemini_models,
    remove_emojis as _remove_emojis,
)


# --- UIコンポーネントおよびスタイルシート（ui_components.py / webui_theme.css） ---
from ui_components import build_custom_emoji_palette, load_theme_css
CUSTOM_EMOJI_PALETTE_CSS = load_theme_css()

MAX_GRADIO_CANDIDATES = 3
GRADIO_AUDIO_COLS_PER_ROW = 8
MAX_GRADIO_CANDIDATES_LIMIT = 3
MAX_GRADIO_LINES_LIMIT = 20
MAX_REF_PREVIEWS = 10

def _resolve_line_caption(
    line_text: str,
    line_idx: int,
    caption_input: str,
) -> tuple[str, str]:
    """行ごとのテキストとキャプションを解決する（案1採用・2層演出アーキテクチャ）。
    - テキスト内の絵文字は一切消さずに完全保持（ModernBERTの間・息遣いトークンとして機能）。
    - ユーザー手動インライン [caption: ...] は最優先でその行のキャプションとする（タグのみ除去）。
    - キャプション欄が複数行入力されている場合、各行（1行目, 2行目...）に対応するキャプションを1対1で割り当て。
    - キャプション欄が1行のみの場合は全行共通キャプションとして適用。
    
    Returns: (text_with_emojis, line_caption)
    """
    clean_text = line_text.strip()

    # 1. ユーザー手動インライン指定 [caption: ...] の検知（最優先）
    inline_match = re.search(r'\[caption:\s*([^\]]+)\]', clean_text, re.IGNORECASE)
    if inline_match:
        inline_caption = inline_match.group(1).strip()
        # [caption: ...] のタグのみを除去（絵文字は完全に保持！）
        clean_text = re.sub(r'\[caption:\s*[^\]]+\]', '', clean_text).strip()
        return clean_text, inline_caption

    # 2. キャプション入力欄を行ごとに分割
    raw_captions = [c.strip() for c in caption_input.split('\n') if c.strip()]
    if not raw_captions:
        return clean_text, ""

    if len(raw_captions) == 1:
        # 1行のみの場合: 全行共通キャプション
        return clean_text, raw_captions[0]

    # 複数行の場合: 行番号に対応するキャプション（行数が足りない場合は最後の行を継承）
    if line_idx < len(raw_captions):
        assigned_caption = raw_captions[line_idx]
    else:
        assigned_caption = raw_captions[-1]

    return clean_text, assigned_caption


def _default_checkpoint() -> str:
    candidates = sorted(
        [
            *Path(".").glob("**/checkpoint_*.pt"),
            *(
                path
                for path in Path(".").glob("**/checkpoint_*.safetensors")
                if not is_speaker_inversion_safetensors_path(path)
            ),
        ]
    )
    if not candidates:
        return "Aratako/Irodori-TTS-v4.1-Small"
    preferred = [
        path
        for path in candidates
        if "caption" in str(path).lower() or "voice_design" in str(path).lower()
    ]
    if preferred:
        return str(preferred[-1])
    return str(candidates[-1])


def _list_checkpoint_choices() -> list[str]:
    official_models = [
        "Aratako/Irodori-TTS-v4.1-Small",
        "Aratako/Irodori-TTS-v4.1-Small-MF",
        "Aratako/Irodori-TTS-v4-Large",
    ]
    local_candidates = [
        str(p)
        for p in sorted(
            [
                *Path(".").glob("**/checkpoint_*.pt"),
                *(
                    path
                    for path in Path(".").glob("**/checkpoint_*.safetensors")
                    if not is_speaker_inversion_safetensors_path(path)
                ),
            ]
        )
    ]
    return list(dict.fromkeys(official_models + local_candidates))


def _default_model_device() -> str:
    return default_runtime_device()


def _default_codec_device() -> str:
    return default_runtime_device()


def _precision_choices_for_device(device: str) -> list[str]:
    raw_choices = list_available_runtime_precisions(device)
    # 実在・安定動作する fp32, bf16 のみに完全統一（fp16 は完全排除）
    filtered = [p for p in raw_choices if p in ("fp32", "bf16")]
    return filtered if filtered else ["fp32"]



def _on_model_device_change(device: str) -> gr.Dropdown:
    choices = _precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])


def _on_codec_device_change(device: str) -> gr.Dropdown:
    choices = _precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])


def _parse_optional_float(raw: str | None, label: str) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() == "none":
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a float or blank.") from exc


def _parse_optional_int(raw: str | None, label: str) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() == "none":
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an int or blank.") from exc


def _format_timings(stage_timings: list[tuple[str, float]], total_to_decode: float) -> str:
    lines = [
        "[timing] ---- request ----",
        *[f"[timing] {name}: {sec * 1000.0:.1f} ms" for name, sec in stage_timings],
        f"[timing] total_to_decode: {total_to_decode:.3f} s",
    ]
    return "\n".join(lines)


def _coerce_gradio_file_path(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, dict):
        for key in ("path", "name"):
            candidate = value.get(key)
            if candidate is not None and str(candidate).strip():
                return str(candidate)
        return None
    candidate = getattr(value, "name", None)
    if candidate is not None and str(candidate).strip():
        return str(candidate)
    text = str(value).strip()
    return text or None


def _resolve_ref_wavs(uploaded_audio: object) -> list[str] | None:
    if uploaded_audio is None:
        return None
    values = uploaded_audio if isinstance(uploaded_audio, (list, tuple)) else [uploaded_audio]
    paths = [_coerce_gradio_file_path(p) for p in values]
    valid_paths = [p for p in paths if p is not None and Path(p).is_file()]
    return valid_paths or None


def _resolve_speaker_embedding(
    uploaded_embedding: object,
    speaker_embedding_path_raw: str | None,
) -> str | None:
    uploaded_path = _coerce_gradio_file_path(uploaded_embedding)
    raw_path = None
    if speaker_embedding_path_raw is not None and str(speaker_embedding_path_raw).strip():
        raw_path = str(speaker_embedding_path_raw).strip()
    if uploaded_path is not None and raw_path is not None:
        raise gr.Error("Speaker Embedding のファイルアップロードとパス手入力はどちらか一方のみ指定してください。")
    return uploaded_path if uploaded_path is not None else raw_path


def _on_add_ref_wavs(new_files: object, current_list: list[str] | None) -> tuple[object, ...]:
    """参照音声ファイルがドロップされた際に、既存リストへ追加蓄積し、プレイヤーと警告を更新した上でドロップ枠を空に戻す"""
    accumulated = list(current_list or [])
    new_paths = _resolve_ref_wavs(new_files) or []
    for p in new_paths:
        if p not in accumulated:
            accumulated.append(p)
            
    total_count = len(accumulated)
    player_updates = [gr.update(value=None, visible=False) for _ in range(MAX_REF_PREVIEWS)]
    total_sec = 0.0
    
    for i, path in enumerate(accumulated):
        dur = _get_audio_duration(path)
        total_sec += dur
        if i < MAX_REF_PREVIEWS:
            p_name = Path(path).name
            player_updates[i] = gr.update(
                value=path,
                visible=True,
                label=f"参照音声 {i + 1:02d} プレビュー ({dur:.1f}s: {p_name})"
            )
            
    if total_count == 0:
        status_md = ""
    else:
        status_lines = []
        if total_count > MAX_REF_PREVIEWS:
            status_lines.append(f"⚠️ **[個数警告]** {total_count} 個のファイルが読み込まれました。個別プレビューは先頭 {MAX_REF_PREVIEWS} 個のみ表示されます（音声合成には全 {total_count} 個が連結して使用されます）。")
        if total_sec > 120.0:
            status_lines.append(f"⚠️ **[秒数警告]** 参照音声の合計が **{total_sec:.1f} 秒** です（推奨上限 120 秒超過）。推論時に 120 秒以降の音声は自動的に切り詰められます。")
        else:
            status_lines.append(f"ℹ️ **参照音声ステータス:** {total_count} 件読み込み完了（合計 **{total_sec:.1f} 秒** / 推奨上限 120 秒）")
        status_md = "\n\n".join(status_lines)
        
    return (*player_updates, gr.update(value=status_md, visible=bool(status_md)), accumulated, gr.update(value=None))


def _on_clear_ref_wavs() -> tuple[object, ...]:
    """登録された参照音声をすべてクリアしてリセットする"""
    player_updates = [gr.update(value=None, visible=False) for _ in range(MAX_REF_PREVIEWS)]
    return (*player_updates, gr.update(value="", visible=False), [], gr.update(value=None))


def _resolve_checkpoint_path(raw_checkpoint: str) -> str:
    checkpoint = str(raw_checkpoint).strip()
    if checkpoint == "":
        raise ValueError("checkpoint is required.")

    suffix = Path(checkpoint).suffix.lower()
    if suffix in {".pt", ".safetensors"}:
        return checkpoint

    resolved = download_hf_checkpoint(checkpoint)
    print(f"[gradio] checkpoint: hf://{checkpoint} -> {resolved}", flush=True)
    return str(resolved)


def _build_runtime_key(
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
) -> RuntimeKey:
    checkpoint_path = _resolve_checkpoint_path(checkpoint)
    return RuntimeKey(
        checkpoint=checkpoint_path,
        model_device=str(model_device),
        codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
        model_precision=str(model_precision),
        codec_device=str(codec_device),
        codec_precision=str(codec_precision),
        compile_model=False,
        compile_dynamic=False,
    )


def _load_model(
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
    enable_watermark: bool,
) -> str:
    runtime_key = _build_runtime_key(
        checkpoint=checkpoint,
        model_device=model_device,
        model_precision=model_precision,
        codec_device=codec_device,
        codec_precision=codec_precision,
    )
    _, reloaded = get_cached_runtime(runtime_key)
    # 選択されたモデル・デバイス・精度を設定ファイルに自動記憶
    cfg = _load_saved_config()
    cfg["checkpoint"] = str(checkpoint).strip()
    cfg["model_device"] = str(model_device).strip()
    cfg["model_precision"] = str(model_precision).strip()
    cfg["codec_device"] = str(codec_device).strip()
    cfg["codec_precision"] = str(codec_precision).strip()
    _save_config(cfg)

    if reloaded:
        status = "loaded model into memory"
    else:
        status = "model already loaded; reused existing runtime"
    return (
        f"{status}\n"
        f"checkpoint: {runtime_key.checkpoint}\n"
        f"model_device: {runtime_key.model_device}\n"
        f"model_precision: {runtime_key.model_precision}\n"
        f"codec_device: {runtime_key.codec_device}\n"
        f"codec_precision: {runtime_key.codec_precision}"
    )



def _add_emojis_with_gemini(llm_type: str, api_key: str, model_name: str, text: str, progress=gr.Progress(track_tqdm=True)) -> str:
    """Gemini APIまたはローカルOllamaを叩いて絵文字を付与する（llm_clientへ移譲）"""
    # 設定ファイルへ即座に自動保存（トリガー1：絵文字付与時）
    try:
        cfg = _load_saved_config()
        cfg["llm_type"] = llm_type
        cfg["gemini_api_key"] = str(api_key).strip()
        if llm_type == "Ollama (Local)":
            cfg["ollama_model"] = model_name
        else:
            cfg["gemini_model"] = model_name
        _save_config(cfg)
    except Exception as e:
        print(f"[Config Error] Failed to save config on Add Emojis: {e}")


    def _progress_cb(ratio: float, desc: str):
        progress(ratio, desc=desc)

    def _warn_cb(msg: str):
        gr.Warning(msg)

    def _info_cb(msg: str):
        gr.Info(msg)

    return _llm_add_emojis(
        llm_type=llm_type,
        api_key=api_key,
        model_name=model_name,
        text=text,
        progress_callback=_progress_cb,
        warning_callback=_warn_cb,
        info_callback=_info_cb,
    )

def _run_generation(
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
    enable_watermark: bool,
    text: str,
    caption: str,
    uploaded_audio: object,
    uploaded_speaker_embedding: object,
    speaker_embedding_path_raw: str,
    seconds_raw: str,
    duration_scale: float,
    num_steps: int,
    num_candidates: int,
    seed_raw: str,
    cfg_guidance_mode: str,
    cfg_scale_text: float,
    cfg_scale_caption: float,
    cfg_scale_speaker: float,
    cfg_scale_raw: str,
    cfg_min_t: float,
    cfg_max_t: float,
    t_schedule_mode: str,
    sway_coeff: float,
    context_kv_cache: bool,
    truncation_factor_raw: str,
    rescale_k_raw: str,
    rescale_sigma_raw: str,
    speaker_kv_scale_raw: str,
    speaker_kv_min_t_raw: str,
    speaker_kv_max_layers_raw: str,
    max_text_len_raw: str,
    max_caption_len_raw: str,
    lora_adapter_raw: str,
    output_dir_input: str,
    filename_pattern_input: str,
    gemini_api_key: str,
    pad_silence_front_sec: float,
    pad_silence_back_sec: float,
    merge_silence_front_sec: float,
    merge_silence_sec: float,
    merge_silence_back_sec: float,
    trim_threshold: float,
    trim_margin_ms: float,
    tail_margin_seconds: float,
    tail_fade_enabled: bool,
    llm_type: str,
    gemini_model: str,
    ollama_model: str,
    active_speaker_tab: str = "tab_ref_audio",
    progress=gr.Progress(track_tqdm=True),
) -> tuple[object, ...]:
    def stdout_log(msg: str) -> None:
        print(msg, flush=True)

    runtime_key = _build_runtime_key(
        checkpoint=checkpoint,
        model_device=model_device,
        model_precision=model_precision,
        codec_device=codec_device,
        codec_precision=codec_precision,
    )

    input_texts = [t.strip() for t in text.split('\n') if t.strip()]
    if not input_texts:
        raise gr.Error("テキストが入力されていません。")
    # 20行超過時はエラー画面を出さず、先頭20行に自動切り詰めて安全に実行継続
    if len(input_texts) > MAX_GRADIO_LINES_LIMIT:
        input_texts = input_texts[:MAX_GRADIO_LINES_LIMIT]

    requested_candidates = int(num_candidates)
    if requested_candidates <= 0:
        requested_candidates = 1
    # バッチ回数超過時もエラーを出さず、最大値3に自動クランプ
    if requested_candidates > MAX_GRADIO_CANDIDATES_LIMIT:
        requested_candidates = MAX_GRADIO_CANDIDATES_LIMIT

    caption_value = str(caption).strip() if caption else ""
    manual_seconds = _parse_optional_float(seconds_raw, "seconds")
    max_text_len = _parse_optional_int(max_text_len_raw, "max_text_len")
    max_caption_len = _parse_optional_int(max_caption_len_raw, "max_caption_len")
    lora_adapter = str(lora_adapter_raw).strip() if lora_adapter_raw else None

    cfg_scale = _parse_optional_float(cfg_scale_raw, "cfg_scale")
    truncation_factor = _parse_optional_float(truncation_factor_raw, "truncation_factor")
    rescale_k = _parse_optional_float(rescale_k_raw, "rescale_k")
    rescale_sigma = _parse_optional_float(rescale_sigma_raw, "rescale_sigma")
    speaker_kv_scale = _parse_optional_float(speaker_kv_scale_raw, "speaker_kv_scale")
    speaker_kv_min_t = _parse_optional_float(speaker_kv_min_t_raw, "speaker_kv_min_t")
    speaker_kv_max_layers = _parse_optional_int(speaker_kv_max_layers_raw, "speaker_kv_max_layers")
    seed = _parse_optional_int(seed_raw, "seed")

    # タブ選択状態に応じた自動排他制御（非選択タブの設定は自動的に無効化・無視）
    if active_speaker_tab == "tab_speaker_embed":
        ref_wav_paths = []
        speaker_embedding = _resolve_speaker_embedding(
            uploaded_embedding=uploaded_speaker_embedding,
            speaker_embedding_path_raw=speaker_embedding_path_raw,
        )
    else:
        speaker_embedding = None
        ref_wav_paths = _resolve_ref_wavs(uploaded_audio=uploaded_audio)

    runtime, reloaded = get_cached_runtime(runtime_key)
    stdout_log(f"[gradio] runtime: {'reloaded' if reloaded else 'reused'}")

    effective_no_ref = (not ref_wav_paths and speaker_embedding is None) or not runtime.model_cfg.use_speaker_condition_resolved
    if effective_no_ref and not speaker_embedding:
        ref_wav_paths = []

    # 決定事項1: 参照音声もSpeaker Embeddingもキャプションもない場合のみ警告中断（いずれかの行に [caption: ...] があれば許可）
    has_any_inline_caption = any('[caption:' in t.lower() for t in input_texts)
    if effective_no_ref and not caption_value and not has_any_inline_caption:
        raise gr.Error("参照音声（Reference Audio）、Speaker Embedding（.speaker.safetensors）、またはVoice Designキャプションのいずれかを指定してください。")

    ref_normalize_db = -16.0
    ref_ensure_max = True

    all_results: list[SamplingRequest] = []
    for line_idx, text_item in enumerate(input_texts):
        # 決定事項2 (案1採用): 行別キャプションおよびインライン指定を解決（絵文字は完全保持してモデルへ渡す）
        text_with_emojis, line_caption = _resolve_line_caption(text_item, line_idx, caption_value)
        no_ref_for_line = bool(effective_no_ref)

        req = SamplingRequest(
            text=text_with_emojis,
            caption=line_caption or None,
            ref_wav=None,
            ref_wavs=ref_wav_paths or None,
            ref_latent=None,
            ref_embed=speaker_embedding,
            no_ref=no_ref_for_line,
            ref_normalize_db=ref_normalize_db,
            ref_ensure_max=bool(ref_ensure_max),
            num_candidates=requested_candidates,
            decode_mode="sequential",
            seconds=manual_seconds,
            duration_scale=float(duration_scale),
            max_ref_seconds=None,
            max_text_len=max_text_len,
            max_caption_len=max_caption_len,
            num_steps=int(num_steps),
            seed=None if seed is None else int(seed),
            cfg_guidance_mode=str(cfg_guidance_mode),
            cfg_scale_text=float(cfg_scale_text),
            cfg_scale_caption=float(cfg_scale_caption),
            cfg_scale_speaker=0.0 if effective_no_ref else float(cfg_scale_speaker),
            cfg_scale=cfg_scale,
            cfg_min_t=float(cfg_min_t),
            cfg_max_t=float(cfg_max_t),
            truncation_factor=truncation_factor,
            rescale_k=rescale_k,
            rescale_sigma=rescale_sigma,
            context_kv_cache=bool(context_kv_cache),
            speaker_kv_scale=speaker_kv_scale,
            speaker_kv_min_t=speaker_kv_min_t,
            speaker_kv_max_layers=speaker_kv_max_layers,
            t_schedule_mode=str(t_schedule_mode),
            sway_coeff=float(sway_coeff),
            trim_tail=True,
            tail_margin_frames=0,
            lora_adapter=lora_adapter,
        )
        all_results.append(req)

    final_result = None
    total_lines = len(all_results)
    for idx, req in enumerate(all_results, start=1):
        line_preview = input_texts[idx - 1][:12] + "..." if len(input_texts[idx - 1]) > 12 else input_texts[idx - 1]
        cap_val = getattr(req, "caption", "") or ""
        cap_preview = f" | 演出: {cap_val[:18]}..." if len(cap_val) > 18 else (f" | 演出: {cap_val}" if cap_val else "")
        progress(0.05 + 0.75 * (idx - 1) / total_lines, desc=f"[音声生成中 {idx}/{total_lines}] {line_preview}{cap_preview}")
        single_result = runtime.synthesize(req, log_fn=stdout_log)
        if final_result is None:
            final_result = single_result
        else:
            final_result.audios.extend(single_result.audios)
            final_result.messages.extend(single_result.messages)
            final_result.stage_timings.extend(single_result.stage_timings)

    result = final_result
    raw_out_dir = str(output_dir_input).strip() if output_dir_input else "outputs"
    raw_filename_pattern = str(filename_pattern_input).strip() if filename_pattern_input else ""

    # 参照音声またはSpeaker Embeddingのファイル名を取得（拡張子なし）— %filename% タグ用
    ref_audio_stem = ""
    if active_speaker_tab == "tab_speaker_embed" or (not ref_wav_paths and speaker_embedding is not None):
        embed_src = None
        if uploaded_speaker_embedding:
            embed_src = getattr(uploaded_speaker_embedding, "name", str(uploaded_speaker_embedding))
        elif speaker_embedding_path_raw:
            embed_src = str(speaker_embedding_path_raw).strip()

        if embed_src:
            stem = Path(embed_src).stem
            # 例: "nodoka.speaker" や "checkpoint_final.speaker" の場合、末尾の ".speaker" を除去
            if stem.endswith(".speaker"):
                stem = stem[:-8]
            ref_audio_stem = stem
    elif ref_wav_paths:
        ref_audio_stem = Path(ref_wav_paths[0]).stem
    elif uploaded_audio:
        if isinstance(uploaded_audio, (list, tuple)):
            if len(uploaded_audio) > 0 and uploaded_audio[0]:
                ref_audio_stem = Path(str(uploaded_audio[0])).stem
        else:
            ref_audio_stem = Path(str(uploaded_audio)).stem
    
    # 指定された設定を設定ファイルに記憶
    cfg = _load_saved_config()

    cfg["checkpoint"] = str(checkpoint).strip()
    cfg["model_device"] = str(model_device).strip()
    cfg["model_precision"] = str(model_precision).strip()
    cfg["codec_device"] = str(codec_device).strip()
    cfg["codec_precision"] = str(codec_precision).strip()
    cfg["output_dir"] = raw_out_dir
    cfg["filename_pattern"] = raw_filename_pattern
    cfg["gemini_api_key"] = str(gemini_api_key).strip()
    cfg["llm_type"] = str(llm_type).strip()
    cfg["gemini_model"] = str(gemini_model).strip()
    cfg["ollama_model"] = str(ollama_model).strip()
    cfg["pad_silence_front_sec"] = float(pad_silence_front_sec)
    cfg["pad_silence_back_sec"] = float(pad_silence_back_sec)
    cfg["merge_silence_front_sec"] = float(merge_silence_front_sec)
    cfg["merge_silence_sec"] = float(merge_silence_sec)
    cfg["merge_silence_back_sec"] = float(merge_silence_back_sec)
    cfg["trim_threshold"] = float(trim_threshold)
    cfg["trim_margin_ms"] = float(trim_margin_ms)
    cfg["tail_margin_seconds"] = float(tail_margin_seconds)
    cfg["tail_fade_enabled"] = bool(tail_fade_enabled)
    # Sampling & Voice Design 設定を自動保存
    cfg["num_steps"] = int(num_steps)
    cfg["num_candidates"] = int(num_candidates)
    cfg["seed_raw"] = str(seed_raw).strip()
    cfg["cfg_guidance_mode"] = str(cfg_guidance_mode).strip()
    cfg["cfg_scale_text"] = float(cfg_scale_text)
    cfg["cfg_scale_caption"] = float(cfg_scale_caption)
    cfg["cfg_scale_speaker"] = float(cfg_scale_speaker)
    cfg["caption"] = str(caption).strip() if caption else ""
    cfg["seconds_raw"] = str(seconds_raw).strip() if seconds_raw else ""
    cfg["duration_scale"] = float(duration_scale)
    cfg["t_schedule_mode"] = str(t_schedule_mode).strip()
    cfg["sway_coeff"] = float(sway_coeff)
    _save_config(cfg)
    
    # プレースホルダー（マクロ）の置換処理（一般的な%YYYY%, %MM%, %DD%等の様式に対応）
    now = datetime.now()
    stamp_date = now.strftime("%Y-%m-%d")
    stamp_time = now.strftime("%H-%M-%S")
    
    resolved_out_dir = raw_out_dir
    resolved_out_dir = resolved_out_dir.replace("%date%", stamp_date)
    resolved_out_dir = resolved_out_dir.replace("%time%", stamp_time)
    resolved_out_dir = resolved_out_dir.replace("%YYYY%", now.strftime("%Y"))
    resolved_out_dir = resolved_out_dir.replace("%MM%", now.strftime("%m"))
    resolved_out_dir = resolved_out_dir.replace("%DD%", now.strftime("%d"))
    resolved_out_dir = resolved_out_dir.replace("%hh%", now.strftime("%H"))
    resolved_out_dir = resolved_out_dir.replace("%mm%", now.strftime("%M"))
    resolved_out_dir = resolved_out_dir.replace("%ss%", now.strftime("%S"))
    
    out_dir = Path(resolved_out_dir) if resolved_out_dir else Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    progress(0.82, desc="[保存処理中] 音声トリミング＆個別WAV書き出し中...")
    
    all_out_paths: list[str] = []
    total_files = len(result.audios)
    import torch
    num_front_frames = int(float(pad_silence_front_sec) * result.sample_rate) if pad_silence_front_sec else 0
    num_back_frames = int(float(pad_silence_back_sec) * result.sample_rate) if pad_silence_back_sec else 0
    
    # マージ用に、前後のパディングを載せる前のトリミング済み音声を保持するリスト
    trimmed_audios_list: list[torch.Tensor] = []

    for i, audio in enumerate(result.audios, start=1):
        # 元々の音声の最初と最後にある無音区間（ノイズ閾値以下）をトリミング
        trimmed_audio = _trim_silence(audio, threshold=float(trim_threshold), margin_ms=float(trim_margin_ms), sample_rate=result.sample_rate)
        # 語尾フェードアウトが有効な場合、トリミング後のセリフ末尾に指定秒数のコサイン（S字）フェードアウトを適用
        if bool(tail_fade_enabled) and float(tail_margin_seconds) > 0:
            trimmed_audio = _apply_tail_fade(
                trimmed_audio,
                fade_sec=float(tail_margin_seconds),
                sample_rate=result.sample_rate,
            )
        trimmed_audios_list.append(trimmed_audio)
        
        # トリミング後の音声に対して指定の前後無音を追加
        padded_audio = _pad_silence(
            trimmed_audio,
            pad_front_sec=float(pad_silence_front_sec) if pad_silence_front_sec else 0.0,
            pad_back_sec=float(pad_silence_back_sec) if pad_silence_back_sec else 0.0,
            sample_rate=result.sample_rate,
        )

        cand_count = int(num_candidates) if num_candidates else 1
        line_idx = (i - 1) // cand_count + 1
        cand_idx = (i - 1) % cand_count + 1

        if cand_count > 1:
            num_str = f"B{cand_idx:02d}-L{line_idx:02d}"
        else:
            num_str = f"{line_idx:03d}"

        if raw_filename_pattern:
            resolved_name = raw_filename_pattern
            resolved_name = resolved_name.replace("%date%", stamp_date)
            resolved_name = resolved_name.replace("%time%", stamp_time)
            resolved_name = resolved_name.replace("%filename%", ref_audio_stem)
            # %filename% 展開で空文字になった場合の連続アンダースコアを正規化
            while "__" in resolved_name:
                resolved_name = resolved_name.replace("__", "_")
            resolved_name = resolved_name.strip("_")
            if total_files > 1:
                filename = f"irodori_{resolved_name}_{num_str}.wav"
            else:
                filename = f"irodori_{resolved_name}.wav"
        else:
            if total_files > 1:
                filename = f"irodori_{num_str}.wav"
            else:
                filename = f"irodori.wav"
            
        out_path = save_wav(
            out_dir / filename,
            padded_audio,
            result.sample_rate,
        )
        all_out_paths.append(str(out_path))

    # 候補数（num_candidates）を取得
    cand_count = int(num_candidates) if num_candidates else 1
    
    merged_wav_paths = []
    
    # 各候補の系列（0 ... cand_count-1）ごとにループ
    for c_idx in range(cand_count):
        # この候補系列に属する音声（各行の候補 c_idx）のみを抽出
        merge_candidates = []
        for idx, trimmed_audio in enumerate(trimmed_audios_list):
            if idx % cand_count == c_idx:
                merge_candidates.append(trimmed_audio)
        
        merged_wav_path = None
        # この候補系列の音声が2ファイル以上（改行ありの複数入力時）の時のみ結合処理を実行
        if len(merge_candidates) > 1:
            progress(0.93, desc="[結合処理中] 全行WAVマージファイルを結合中...")
            merge_suffix = f"MERGED_B{c_idx + 1:02d}"
            if raw_filename_pattern:
                resolved_name = raw_filename_pattern
                resolved_name = resolved_name.replace("%date%", stamp_date)
                resolved_name = resolved_name.replace("%time%", stamp_time)
                resolved_name = resolved_name.replace("%filename%", ref_audio_stem)
                while "__" in resolved_name:
                    resolved_name = resolved_name.replace("__", "_")
                resolved_name = resolved_name.strip("_")
                output_filename = f"irodori_{resolved_name}_{merge_suffix}.wav"
            else:
                output_filename = f"irodori_{merge_suffix}.wav"

            merged_path = out_dir / output_filename
            print(f"\n[WAV Merger] --- STARTING MERGE PROCESS FOR CANDIDATE {c_idx + 1} ---")
            merged_wav_path = _merge_audio_candidates(
                audio_list=merge_candidates,
                sample_rate=result.sample_rate,
                front_silence_sec=float(merge_silence_front_sec) if merge_silence_front_sec else 0.0,
                interval_silence_sec=float(merge_silence_sec) if merge_silence_sec else 0.0,
                back_silence_sec=float(merge_silence_back_sec) if merge_silence_back_sec else 0.0,
                output_path=merged_path,
            )
            if merged_wav_path:
                print(f"[WAV Merger] SUCCESS: Successfully merged {len(merge_candidates)} files into: {output_filename}")
            else:
                print(f"[WAV Merger ERROR] FAILED during merge process for candidate {c_idx + 1}.")
        
        if merged_wav_path:
            merged_wav_paths.append(merged_wav_path)

    runtime_msg = "runtime: reloaded" if reloaded else "runtime: reused"
    detail_lines = [
        f"[Summary] {len(input_texts)} input lines processed.",
        f"{runtime_msg}",
        f"Total Candidates Generated: {len(result.audios)}",
        *[f"Input Line {idx+1} ({input_texts[idx]}): " for idx in range(len(input_texts))],
        *[f"  -> Saved Candidate {k+1}: {path}" for k, path in enumerate(all_out_paths)],
    ]
    
    if merged_wav_paths:
        detail_lines.append(f"=========================================")
        detail_lines.append(f"[MERGED] {len(merged_wav_paths)} candidate merge files successfully combined!")
        for path in merged_wav_paths:
            detail_lines.append(f"Path: {path}")
    elif not sf and len(all_out_paths) > 1:
        detail_lines.append(f"=========================================")
        detail_lines.append(f"⚠️ [WARNING] soundfile がインストールされていないため、WAVファイルの自動結合をスキップしました。")
        detail_lines.append(f"結合機能を利用するには、環境で以下を実行して再起動してください:")
        detail_lines.append(f"  uv pip install soundfile")

    detail_text = "\n".join(detail_lines)
    timing_text = _format_timings(result.stage_timings, result.total_to_decode)
    stdout_log(f"[gradio] saved {len(all_out_paths)} candidates across all inputs")

    # 1. 個別プレイヤーの更新情報リスト (MAX_GRADIO_CANDIDATES_LIMIT * MAX_GRADIO_LINES_LIMIT 個分)
    audio_updates = [gr.update(value=None) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT * MAX_GRADIO_LINES_LIMIT)]
    
    # 生成された音声を正しい2次元インデックス位置にマッピング
    for i, out_path in enumerate(all_out_paths):
        l_idx = i // cand_count
        c_idx = i % cand_count
        if c_idx < MAX_GRADIO_CANDIDATES_LIMIT and l_idx < MAX_GRADIO_LINES_LIMIT:
            flat_idx = c_idx * MAX_GRADIO_LINES_LIMIT + l_idx
            audio_updates[flat_idx] = gr.update(value=out_path)
            
    # 2. マージプレイヤーの更新情報リスト (MAX_GRADIO_CANDIDATES_LIMIT 個分)
    merged_updates = [gr.update(value=None) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT)]
    for c_idx, m_path in enumerate(merged_wav_paths):
        if c_idx < MAX_GRADIO_CANDIDATES_LIMIT:
            merged_updates[c_idx] = gr.update(value=m_path)
            
    # 3. 各アコーディオンの表示・非表示の更新情報 (MAX_GRADIO_CANDIDATES_LIMIT 個分)
    accordion_updates = []
    for c in range(MAX_GRADIO_CANDIDATES_LIMIT):
        if c < cand_count:
            accordion_updates.append(gr.update(visible=True))
        else:
            accordion_updates.append(gr.update(visible=False))

    progress(1.0, desc="[完了] 音声生成が完了しました！")
    return (*audio_updates, *merged_updates, *accordion_updates, detail_text, timing_text)


def _clear_previous_audios():
    """Generateボタン押下時に直ちに前回の古いプレイヤーをクリアする"""
    cleared_audios = [gr.update(value=None) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT * MAX_GRADIO_LINES_LIMIT)]
    cleared_merged = [gr.update(value=None) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT)]
    cleared_accordions = [gr.update(visible=(c == 0)) for c in range(MAX_GRADIO_CANDIDATES_LIMIT)]
    return (*cleared_audios, *cleared_merged, *cleared_accordions)


def _clear_runtime_cache() -> str:
    clear_cached_runtime()
    return "cleared loaded model from memory"


def _select_output_dir(current_dir: str) -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        selected_dir = filedialog.askdirectory(title="保存先フォルダを選択", initialdir=current_dir if current_dir else None)
        root.destroy()
        return selected_dir if selected_dir else current_dir
    except Exception as e:
        print(f"[GUI Warning] フォルダ選択ダイアログを開けませんでした (ヘッドレス環境等): {e}")
        return current_dir


def build_ui() -> gr.Blocks:
    defaults = _load_defaults()
    saved = _load_saved_config()
    acc_open = saved.get("accordion_open", {})

    RESET_CONFIRM_JS = "() => confirm('このアコーディオンの設定を出荷時初期値（デフォルト）にリセットしますか？\\n※現在の設定値は破棄されます。')"

    default_api_key = saved.get("gemini_api_key", "")
    default_llm_type = saved.get("llm_mode", "Gemini API")
    default_gemini_model = saved.get("gemini_model", "")
    default_ollama_model = saved.get("ollama_model", "")
    default_checkpoint = saved.get("checkpoint", _default_checkpoint())
    default_model_device = saved.get("model_device", _default_model_device())
    default_codec_device = saved.get("codec_device", _default_codec_device())
    device_choices = list_available_runtime_devices()
    if default_model_device not in device_choices:
        default_model_device = _default_model_device()
    if default_codec_device not in device_choices:
        default_codec_device = _default_codec_device()

    model_precision_choices = _precision_choices_for_device(default_model_device)
    codec_precision_choices = _precision_choices_for_device(default_codec_device)
    default_model_precision = saved.get("model_precision", model_precision_choices[0])
    default_codec_precision = saved.get("codec_precision", codec_precision_choices[0])
    if default_model_precision not in model_precision_choices:
        default_model_precision = model_precision_choices[0]
    if default_codec_precision not in codec_precision_choices:
        default_codec_precision = codec_precision_choices[0]

    with gr.Blocks(title="【改造版】Irodori-TTS Enhanced Plus") as demo:
        gr.Markdown("# Irodori-TTS Enhanced Plus v0.3.1（機能拡張・魔改造版）")
        gr.Markdown("**機能:** テキスト入力欄に複数行で入力すると、各行が独立した生成リクエストとして連続実行されます。")

        with gr.Accordion("LLM Settings (Emoji Support)", open=bool(acc_open.get("llm_settings", False)), elem_classes=["custom-accordion-box"]) as acc_llm:
            import os
            
            # --- Geminiモデルの動的取得（最新バージョン優先ソート） ---
            def _get_gemini_models(api_key: str) -> list[str]:
                return _llm_get_gemini_models(api_key)

            def _get_ollama_models():
                import urllib.request
                import json
                try:
                    req = urllib.request.Request("http://localhost:11434/api/tags")
                    with urllib.request.urlopen(req, timeout=3.0) as response:
                        res = json.loads(response.read().decode('utf-8'))
                        models = [m['name'] for m in res.get('models', [])]
                        if models:
                            print(f"[Ollama] インストール済みモデルを検出: {models}")
                            return models, gr.update(choices=models, value=models[0], label="Ollama Model (接続OK)")
                except Exception as e:
                    print(f"[Ollama] 接続に失敗しました（未起動）。")
                return [], gr.update(choices=["⚠️ Ollama未起動 (ローカルで起動してください)"], value="⚠️ Ollama未起動 (ローカルで起動してください)", label="Ollama Model (未接続)")

            # 初期起動時のOllama検出
            initial_ollama_choices, initial_ollama_update = _get_ollama_models()
            active_ollama_model = initial_ollama_choices[0] if initial_ollama_choices else "⚠️ Ollama未起動 (ローカルで起動してください)"

            # 初期起動時のGemini最新モデル動的検出
            initial_gemini_choices = _get_gemini_models(default_api_key)
            active_gemini_model = initial_gemini_choices[0] if initial_gemini_choices else "gemini-2.5-flash"

            gemini_api_key = gr.Textbox(
                label="Gemini API Key",
                placeholder="Google AI Studioで取得したAPIキーを入力してください",
                type="text",
                value=default_api_key,
                info="Gemini API使用時のみ有効です。セッション中のみ有効で、Generate（生成）実行時に自動保存されます。",
                elem_id="gemini-api-key"
            )
            gemini_model = gr.Dropdown(
                label="Gemini Model",
                choices=initial_gemini_choices,
                value=active_gemini_model,
                allow_custom_value=True,
                info="自動感情付与に使用するGeminiモデル。"
            )
            ollama_model = gr.Dropdown(
                label=initial_ollama_update.get("label", "Ollama Model"),
                choices=initial_ollama_choices,
                value=active_ollama_model,
                allow_custom_value=True,
                info="自動感情付与に使用するOllamaモデル。"
            )
            with gr.Row():
                reload_gemini_btn = gr.Button("🔄 Geminiモデルリスト更新", variant="secondary")
                reload_ollama_btn = gr.Button("🔄 Ollamaモデルリスト更新", variant="secondary")
                reset_llm_btn = gr.Button("🔄 LLM設定を一括リセット", variant="stop")


        with gr.Accordion("出力設定 (Output Settings)", open=bool(acc_open.get("output_settings", False)), elem_classes=["custom-accordion-box"]) as acc_output:
            default_out_dir = saved.get("output_dir", "outputs")
            with gr.Row():
                output_dir_input = gr.Textbox(
                    label="Output Directory",
                    value=default_out_dir,
                    placeholder="保存先フォルダのフルパスを入力または選択してください（例: D:\\Irodori_Outputs\\%date%\\%time%）",
                    info="空欄の場合は outputs に保存されます。パス内に %date% や %time% 等を含めると、実行時の日付・時間フォルダを自動生成します。Generate（生成）実行時に、このパスが自動保存されます。",
                    elem_id="output-dir-input",
                    scale=4
                )
                select_dir_btn = gr.Button("📂 フォルダ選択", scale=1)
            filename_pattern_input = gr.Textbox(
                label="Output Filename Pattern（任意）",
                value=saved.get("filename_pattern", "%date%_%time%_%filename%"),
                placeholder="例: %date%_%time%_%filename%",
                elem_id="filename-pattern-input"
            )
            gr.HTML("""
            <div class="tag-info-box">
                📝 <b>使用可能タグ:</b> <code>%date%</code> (日付 YYYY-MM-DD) / <code>%time%</code> (時刻 HH-mm-SS) / <code>%filename%</code> (参照音声名)<br>
                — 空欄時は <code>irodori_連番.wav</code>、パターン指定時は <code>irodori_{パターン}_連番.wav</code> で出力されます。
            </div>
            """)
            with gr.Row():
                reset_output_btn = gr.Button("🔄 出力設定を一括リセット", variant="stop")

        with gr.Accordion("音声加工・無音トリミング設定 (Audio Processing & Silence Settings)", open=bool(acc_open.get("audio_processing", False)), elem_classes=["custom-accordion-box"]) as acc_audio_proc:
            # 語尾フェードアウト設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">🎵 語尾フェードアウト設定</div>')
                tail_fade_enabled = gr.Checkbox(
                    label="語尾フェードアウトを有効にする",
                    value=saved.get("tail_fade_enabled", False),
                    info="ONにすると無音トリミング後のセリフ末尾に指定秒数の滑らかなコサイン（S字）フェードアウトを適用します。"
                )
                tail_margin_seconds = gr.Slider(
                    label="フェードアウト長 (秒)",
                    value=saved.get("tail_margin_seconds", 0.25),
                    minimum=0.05,
                    maximum=2.0,
                    step=0.05,
                    info="セリフ末尾に適用するフェードアウトの長さ（秒）。長いほど余韻が柔らかく消えます。"
                )

            # トリミング設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">✂️ トリミング設定</div>')
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<label style="font-weight:700; font-size:13px; margin-bottom:2px; color:inherit;">トリム閾値</label><div style="font-size:12px; opacity:0.85; margin-bottom:6px;">この値以下の振幅を無音と判定してカット。0でトリム無効化。小さいほど多くの音を残す。</div>')
                        trim_threshold = gr.Slider(
                            value=saved.get("trim_threshold", 0.001),
                            minimum=0.0,
                            maximum=0.01,
                            step=0.0005,
                            show_label=False
                        )
                    with gr.Column(scale=1):
                        gr.HTML('<label style="font-weight:700; font-size:13px; margin-bottom:2px; color:inherit;">トリムマージン (ms)</label><div style="font-size:12px; opacity:0.85; margin-bottom:6px;">トリム後に前後に残す安全余白（ミリ秒）。この区間はフェードイン/アウトで滑らかに処理される。</div>')
                        trim_margin_ms = gr.Slider(
                            value=saved.get("trim_margin_ms", 20),
                            minimum=0,
                            maximum=200,
                            step=5,
                            show_label=False
                        )
                            
            # 個別ファイル用無音設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">📄 個別ファイル用無音設定</div>')
                with gr.Row():
                    pad_silence_front_sec = gr.Slider(
                        label="前部無音追加 (秒)",
                        value=saved.get("pad_silence_front_sec", 0.0),
                        minimum=0.0,
                        maximum=5.0,
                        step=0.1,
                        info="書き出す個別音声ファイルの先頭に付加する無音秒数。"
                    )
                    pad_silence_back_sec = gr.Slider(
                        label="後部無音追加 (秒)",
                        value=saved.get("pad_silence_back_sec", 0.0),
                        minimum=0.0,
                        maximum=5.0,
                        step=0.1,
                        info="書き出す個別音声ファイルの末尾に付加する無音秒数。"
                    )

            # Mergeファイル用無音設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">🔗 Mergeファイル用無音設定</div>')
                with gr.Row():
                    merge_silence_front_sec = gr.Slider(
                        label="マージ先頭無音 (秒)",
                        value=saved.get("merge_silence_front_sec", 0.0),
                        minimum=0.0,
                        maximum=5.0,
                        step=0.1,
                        info="結合音声全体の最初（先頭）に付加する無音秒数。"
                    )
                    merge_silence_sec = gr.Slider(
                        label="マージ中間無音 (秒)",
                        value=saved.get("merge_silence_sec", 0.5),
                        minimum=0.0,
                        maximum=5.0,
                        step=0.1,
                        info="結合音声の各行の繋ぎ目（間）に挿入する無音秒数。"
                    )
                    merge_silence_back_sec = gr.Slider(
                        label="マージ末尾無音 (秒)",
                        value=saved.get("merge_silence_back_sec", 0.0),
                        minimum=0.0,
                        maximum=5.0,
                        step=0.1,
                        info="結合音声全体の最後（末尾）に付加する無音秒数。"
                    )
            with gr.Row():
                reset_audio_proc_btn = gr.Button("🔄 音声加工設定を一括リセット", variant="stop")


        with gr.Accordion("モデル読み込み制御 (Model Load/Unload Control)", open=bool(acc_open.get("model_control", False)), elem_classes=["custom-accordion-box"]) as acc_model_ctrl:
            with gr.Row():
                checkpoint_choices = _list_checkpoint_choices()
                checkpoint = gr.Dropdown(
                    label="Checkpoint (.pt/.safetensors or HF repo id)",
                    choices=checkpoint_choices,
                    value=default_checkpoint if default_checkpoint in checkpoint_choices else checkpoint_choices[0],
                    allow_custom_value=True,
                    scale=4,
                    info="公式モデル（Small / Small-MF / Large / Large-MF）またはローカルファイルを選択・手入力可能。"
                )
                model_device = gr.Dropdown(label="Model Device", choices=device_choices, value=default_model_device, scale=1)
                model_precision = gr.Dropdown(label="Model Precision", choices=model_precision_choices, value=default_model_precision, scale=1)
                codec_device = gr.Dropdown(label="Codec Device", choices=device_choices, value=default_codec_device, scale=1)
                codec_precision = gr.Dropdown(label="Codec Precision", choices=codec_precision_choices, value=default_codec_precision, scale=1)
                enable_watermark = gr.State(False)

            with gr.Row():
                load_model_btn = gr.Button("Load Model")
                clear_cache_btn = gr.Button("Unload Model")
                clear_cache_msg = gr.Textbox(label="Model Status", interactive=False, lines=2)
            with gr.Row():
                reset_model_ctrl_btn = gr.Button("🔄 モデル設定を一括リセット", variant="stop")

        text = gr.Textbox(
            label=f"Text (Enter one sentence/phrase per line - 最大{MAX_GRADIO_LINES_LIMIT}行まで)",
            lines=8,
            elem_id="irodori-text-input",
            info=f"※最大{MAX_GRADIO_LINES_LIMIT}行まで入力可能です。21行目以降の改行・追加入力は物理的に制限されます。"
        )
        build_custom_emoji_palette(text)
        
        with gr.Row():
            llm_type = gr.Radio(
                choices=["Gemini API", "Ollama (Local)"],
                value=default_llm_type,
                show_label=False,
                scale=1
            )
            add_emoji_btn = gr.Button("✨ Add Emojis", variant="secondary", scale=2)
        
        caption = gr.Textbox(
            label="Caption / Style Prompt (Voice Design, optional / 複数行で1行毎に指定可能)",
            placeholder="【1行入力】: 全行共通のスタイル指定（例: 明るく元気な若い女性の声）\n【複数行入力】: テキスト各行に1対1で対応するスタイル指定\n※テキスト行内に [caption: ...] と書くとその行を個別上書きできます",
            lines=4,
            value=saved.get("caption", ""),
            info="声質や話し方を自然言語で指定できます。1行なら全行共通、複数行ならテキスト各行に対応して個別に適用されます。"
        )

        active_speaker_tab = gr.State("tab_ref_audio")

        with gr.Tabs():
            with gr.Tab("🎙️ Reference Audio (参照音声クローン)") as tab_ref_audio:
                with gr.Row():
                    ref_wavs = gr.File(
                        label="Reference Audio Upload (1個ずつドロップ、または複数一括ドロップで追加蓄積されます)",
                        type="filepath",
                        file_count="multiple",
                        file_types=["audio"],
                        scale=5,
                    )
                    clear_ref_btn = gr.Button("🗑️ 参照音声を全クリア", variant="secondary", scale=1)

                accumulated_ref_state = gr.State([])
                ref_status_msg = gr.Markdown(value="", visible=False)
                ref_preview_players: list[gr.Audio] = []
                with gr.Column(elem_classes=["audio-results-grid-cand"]):
                    for r_idx in range(MAX_REF_PREVIEWS):
                        ref_player = gr.Audio(
                            label=f"参照音声 {r_idx + 1:02d} プレビュー",
                            type="filepath",
                            interactive=False,
                            visible=False,
                        )
                        ref_preview_players.append(ref_player)

            with gr.Tab("🧬 Speaker Embedding (話者埋め込み safetensors)") as tab_speaker_embed:
                with gr.Row():
                    uploaded_speaker_embedding = gr.File(
                        label="Speaker Embedding Upload (.speaker.safetensors, optional)",
                        type="filepath",
                        file_count="single",
                        file_types=[".safetensors"],
                        scale=1,
                    )
                    speaker_embedding_path_raw = gr.Textbox(
                        label="Speaker Embedding Path (.speaker.safetensors, optional)",
                        value="",
                        placeholder="例: outputs/speaker.speaker.safetensors",
                        info="学習済みの話者埋め込み safetensors ファイルを指定します（参照音声と排他）。",
                        scale=1,
                    )

        with gr.Accordion("Duration & Speed Settings", open=bool(acc_open.get("duration_speed", False)), elem_classes=["custom-accordion-box"]) as acc_duration:
            with gr.Row():
                seconds_raw = gr.Textbox(
                    label="Seconds (手動秒数指定, 空欄=自動推定)",
                    value=saved.get("seconds_raw", ""),
                    placeholder="空欄推奨 (自動推定)",
                    scale=1,
                    info="指定した秒数に強制します。空欄の場合はテキスト長から自動計算されます。"
                )
                duration_scale = gr.Slider(
                    label="Duration Scale (話速倍率)",
                    minimum=0.5,
                    maximum=1.5,
                    value=saved.get("duration_scale", 1.0),
                    step=0.01,
                    scale=2,
                    info="1.0が標準。数値を小さくすると早口に、大きくするとゆっくりになります。（※右端の↺アイコンは前回の保存値に戻し、アコーディオンの一括リセットは出荷時初期値1.0に戻します）"
                )

            with gr.Row():
                reset_duration_btn = gr.Button("🔄 話速・秒数設定を一括リセット", variant="stop")

        with gr.Accordion("Sampling", open=bool(acc_open.get("sampling", False)), elem_classes=["custom-accordion-box"]) as acc_sampling:
            with gr.Row():
                num_steps = gr.Slider(
                    label="Num Steps (生成ステップ数)",
                    minimum=1,
                    maximum=120,
                    value=saved.get("num_steps", 40),
                    step=1,
                    info="通常モデル: 40, MeanFlowモデル(-MF): 4"
                )
                num_candidates = gr.Slider(
                    label="Num Candidates (Per Line)",
                    minimum=1,
                    maximum=MAX_GRADIO_CANDIDATES_LIMIT,
                    value=saved.get("num_candidates", 1),
                    step=1
                )
                seed_raw = gr.Textbox(label="Seed (blank=random)", value=saved.get("seed_raw", ""))
            with gr.Row():
                t_schedule_mode = gr.Dropdown(
                    label="Time Schedule",
                    choices=["linear", "sway"],
                    value=saved.get("t_schedule_mode", "linear")
                )
                sway_coeff = gr.Slider(
                    label="Sway Coeff",
                    minimum=-1.0,
                    maximum=1.5,
                    value=saved.get("sway_coeff", -1.0),
                    step=0.1
                )
            with gr.Row():
                cfg_guidance_mode = gr.Dropdown(
                    label="CFG Guidance Mode",
                    choices=["independent", "joint", "alternating"],
                    value=saved.get("cfg_guidance_mode", "independent")
                )
                cfg_scale_text = gr.Slider(label="CFG Scale Text", minimum=0.0, maximum=10.0, value=saved.get("cfg_scale_text", 3.0), step=0.1)
                cfg_scale_caption = gr.Slider(label="CFG Scale Caption", minimum=0.0, maximum=10.0, value=saved.get("cfg_scale_caption", 3.0), step=0.1)
                cfg_scale_speaker = gr.Slider(label="CFG Scale Speaker", minimum=0.0, maximum=10.0, value=saved.get("cfg_scale_speaker", 5.0), step=0.1)
            with gr.Row():
                reset_sampling_btn = gr.Button("🔄 サンプリング設定を一括リセット", variant="stop")

        with gr.Accordion("Advanced (Optional)", open=bool(acc_open.get("advanced", False)), elem_classes=["custom-accordion-box"]) as acc_advanced:
            cfg_scale_raw = gr.Textbox(label="CFG Scale Override", value=saved.get("cfg_scale_raw", ""))
            with gr.Row():
                cfg_min_t = gr.Number(label="CFG Min t", value=saved.get("cfg_min_t", 0.5))
                cfg_max_t = gr.Number(label="CFG Max t", value=saved.get("cfg_max_t", 1.0))
                context_kv_cache = gr.Checkbox(label="Context KV Cache", value=saved.get("context_kv_cache", True))
            with gr.Row():
                truncation_factor_raw = gr.Textbox(label="Truncation Factor", value=saved.get("truncation_factor_raw", ""))
                rescale_k_raw = gr.Textbox(label="Rescale k", value=saved.get("rescale_k_raw", ""))
                rescale_sigma_raw = gr.Textbox(label="Rescale sigma", value=saved.get("rescale_sigma_raw", ""))
            with gr.Row():
                speaker_kv_scale_raw = gr.Textbox(label="Speaker KV Scale", value=saved.get("speaker_kv_scale_raw", ""))
                speaker_kv_min_t_raw = gr.Textbox(label="Speaker KV Min t", value=saved.get("speaker_kv_min_t_raw", "0.9"))
                speaker_kv_max_layers_raw = gr.Textbox(label="Speaker KV Max Layers", value=saved.get("speaker_kv_max_layers_raw", ""))
            with gr.Row():
                max_text_len_raw = gr.Textbox(label="Max Text Length (optional)", value=saved.get("max_text_len_raw", ""))
                max_caption_len_raw = gr.Textbox(label="Max Caption Length (optional)", value=saved.get("max_caption_len_raw", ""))
                lora_adapter_raw = gr.Textbox(label="LoRA Adapter Directory (optional)", value=saved.get("lora_adapter_raw", ""))
            with gr.Row():
                reset_advanced_btn = gr.Button("🔄 詳細設定を一括リセット", variant="stop")


        generate_btn = gr.Button("Generate", variant="primary")

        group_cols: list[gr.Accordion] = []
        out_audios: list[gr.Audio] = []
        merged_audios: list[gr.Audio] = []

        # 候補（バッチ）ごとのアコーディオン枠組み
        for c in range(MAX_GRADIO_CANDIDATES_LIMIT):
            # 起動時はバッチ 01（c == 0）だけ表示、それ以外は非表示。バッチ 01 は最初から展開(open=True)
            with gr.Accordion(label=f"バッチ {c + 1:02d} 系列", open=(c == 0), visible=(c == 0), elem_classes=["custom-accordion-box", "candidate-group-box"]) as group_col:
                # 1. 個別プレイヤー群（小窓）
                with gr.Column(elem_classes=["audio-results-grid-cand"]):
                    for l in range(MAX_GRADIO_LINES_LIMIT):
                        out_audio = gr.Audio(
                            label=f"Generated Audio (バッチ {c + 1:02d}, 行 {l + 1:02d})",
                            type="filepath",
                            interactive=False,
                            visible=True,
                            elem_classes=["cand-audio-player"],
                        )
                        out_audios.append(out_audio)
                # 2. その系列のマージプレイヤー
                merged_audio = gr.Audio(
                    label=f"Merged Audio (バッチ {c + 1:02d} 全行結合)",
                    type="filepath",
                    interactive=False,
                    visible=True,
                    elem_classes=["merged-audio-player"],
                )
                merged_audios.append(merged_audio)
            group_cols.append(group_col)

        out_log = gr.Textbox(label="Run Log", lines=8)
        out_timing = gr.Textbox(label="Timing", lines=8)

        # リロードボタンの処理
        def _on_reload_click():
            choices, update_dict = _get_ollama_models()
            return update_dict
            
        reload_ollama_btn.click(
            _on_reload_click,
            outputs=[ollama_model]
        )

        def _on_gemini_reload_click(key: str, current_model: str):
            choices = _get_gemini_models(key)
            new_val = current_model if current_model in choices else (choices[0] if choices else "")
            return gr.update(choices=choices, value=new_val)

        reload_gemini_btn.click(
            _on_gemini_reload_click,
            inputs=[gemini_api_key, gemini_model],
            outputs=[gemini_model]
        )

        def _run_add_emojis(l_type, key, g_model, o_model, txt, pr=gr.Progress(track_tqdm=True)):
            chosen_model = o_model if l_type == "Ollama (Local)" else g_model
            return _add_emojis_with_gemini(l_type, key, chosen_model, txt, progress=pr)

        add_emoji_btn.click(
            _run_add_emojis,
            inputs=[llm_type, gemini_api_key, gemini_model, ollama_model, text],
            outputs=[text]
        )

        def _on_llm_type_change(val: str):
            try:
                cfg = _load_config()
                cfg["llm_type"] = str(val).strip()
                _save_config(cfg)
            except Exception:
                pass

        llm_type.change(_on_llm_type_change, inputs=[llm_type])

        # MeanFlowモデル選択時のステップ数自動アシスト
        def _on_checkpoint_change(ckpt_val: str, current_steps: int):
            ckpt_lower = str(ckpt_val).lower()
            if "-mf" in ckpt_lower or "meanflow" in ckpt_lower:
                return 4
            elif current_steps == 4:
                return 40
            return current_steps

        checkpoint.change(
            _on_checkpoint_change,
            inputs=[checkpoint, num_steps],
            outputs=[num_steps]
        )

        generate_btn.click(
            _clear_previous_audios,
            inputs=[],
            outputs=[*out_audios, *merged_audios, *group_cols],
        ).then(
            _run_generation,
            inputs=[
                checkpoint, model_device, model_precision, codec_device, codec_precision,
                enable_watermark, text, caption, accumulated_ref_state,
                uploaded_speaker_embedding, speaker_embedding_path_raw,
                seconds_raw, duration_scale,
                num_steps, num_candidates, seed_raw,
                cfg_guidance_mode, cfg_scale_text, cfg_scale_caption, cfg_scale_speaker, cfg_scale_raw,
                cfg_min_t, cfg_max_t, t_schedule_mode, sway_coeff, context_kv_cache,
                truncation_factor_raw, rescale_k_raw, rescale_sigma_raw,
                speaker_kv_scale_raw, speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
                max_text_len_raw, max_caption_len_raw, lora_adapter_raw,
                output_dir_input,
                filename_pattern_input,
                gemini_api_key,
                pad_silence_front_sec,
                pad_silence_back_sec,
                merge_silence_front_sec,
                merge_silence_sec,
                merge_silence_back_sec,
                trim_threshold,
                trim_margin_ms,
                tail_margin_seconds,
                tail_fade_enabled,
                llm_type,
                gemini_model,
                ollama_model,
                active_speaker_tab,
            ],
            outputs=[*out_audios, *merged_audios, *group_cols, out_log, out_timing],
        )

        tab_ref_audio.select(lambda: "tab_ref_audio", outputs=[active_speaker_tab])
        tab_speaker_embed.select(lambda: "tab_speaker_embed", outputs=[active_speaker_tab])

        model_device.change(_on_model_device_change, inputs=[model_device], outputs=[model_precision])
        codec_device.change(_on_codec_device_change, inputs=[codec_device], outputs=[codec_precision])
        load_model_btn.click(_load_model, inputs=[checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark], outputs=[clear_cache_msg])
        clear_cache_btn.click(_clear_runtime_cache, outputs=[clear_cache_msg])
        ref_wavs.change(
            _on_add_ref_wavs,
            inputs=[ref_wavs, accumulated_ref_state],
            outputs=[*ref_preview_players, ref_status_msg, accumulated_ref_state, ref_wavs],
        )
        clear_ref_btn.click(
            _on_clear_ref_wavs,
            outputs=[*ref_preview_players, ref_status_msg, accumulated_ref_state, ref_wavs],
        )


        select_dir_btn.click(
            _select_output_dir,
            inputs=[output_dir_input],
            outputs=[output_dir_input]
        )


        # 各アコーディオンの一括リセットボタン処理（JavaScript confirm による誤操作防止）
        def _reset_llm_settings():
            gr.Info("LLM設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("gemini_api_key", ""),
                defaults.get("gemini_model", ""),
                defaults.get("ollama_model", ""),
            ]
        reset_llm_btn.click(
            _reset_llm_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[gemini_api_key, gemini_model, ollama_model],
        )

        def _reset_output_settings():
            gr.Info("出力設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("output_dir", "outputs"),
                defaults.get("filename_pattern", "%date%_%time%_%filename%"),
            ]
        reset_output_btn.click(
            _reset_output_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[output_dir_input, filename_pattern_input],
        )

        def _reset_audio_proc_settings():
            gr.Info("音声加工・無音トリミング設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("tail_fade_enabled", False),
                defaults.get("tail_margin_seconds", 0.25),
                defaults.get("trim_threshold", 0.001),
                defaults.get("trim_margin_ms", 20),
                defaults.get("pad_silence_front_sec", 0.0),
                defaults.get("pad_silence_back_sec", 0.0),
                defaults.get("merge_silence_front_sec", 0.0),
                defaults.get("merge_silence_sec", 0.5),
                defaults.get("merge_silence_back_sec", 0.0),
            ]
        reset_audio_proc_btn.click(
            _reset_audio_proc_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[
                tail_fade_enabled,
                tail_margin_seconds,
                trim_threshold,
                trim_margin_ms,
                pad_silence_front_sec,
                pad_silence_back_sec,
                merge_silence_front_sec,
                merge_silence_sec,
                merge_silence_back_sec,
            ],
        )

        def _reset_model_ctrl_settings():
            gr.Info("モデル設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("checkpoint", _default_checkpoint()),
                default_model_device,
                default_model_precision,
                default_codec_device,
                default_codec_precision,
            ]
        reset_model_ctrl_btn.click(
            _reset_model_ctrl_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[
                checkpoint,
                model_device,
                model_precision,
                codec_device,
                codec_precision,
            ],
        )

        def _reset_duration_settings():
            gr.Info("話速・秒数設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("seconds_raw", ""),
                defaults.get("duration_scale", 1.0),
            ]
        reset_duration_btn.click(
            _reset_duration_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[seconds_raw, duration_scale],
        )

        def _reset_sampling_settings():
            gr.Info("サンプリング設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("num_steps", 40),
                defaults.get("num_candidates", 1),
                defaults.get("seed_raw", ""),
                defaults.get("t_schedule_mode", "linear"),
                defaults.get("sway_coeff", -1.0),
                defaults.get("cfg_guidance_mode", "independent"),
                defaults.get("cfg_scale_text", 3.0),
                defaults.get("cfg_scale_caption", 3.0),
                defaults.get("cfg_scale_speaker", 5.0),
            ]
        reset_sampling_btn.click(
            _reset_sampling_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[
                num_steps,
                num_candidates,
                seed_raw,
                t_schedule_mode,
                sway_coeff,
                cfg_guidance_mode,
                cfg_scale_text,
                cfg_scale_caption,
                cfg_scale_speaker,
            ],
        )

        def _reset_advanced_settings():
            gr.Info("詳細設定を出荷時初期値にリセットしました。")
            return [
                defaults.get("cfg_scale_raw", ""),
                defaults.get("cfg_min_t", 0.5),
                defaults.get("cfg_max_t", 1.0),
                defaults.get("context_kv_cache", True),
                defaults.get("truncation_factor_raw", ""),
                defaults.get("rescale_k_raw", ""),
                defaults.get("rescale_sigma_raw", ""),
                defaults.get("speaker_kv_scale_raw", ""),
                defaults.get("speaker_kv_min_t_raw", "0.9"),
                defaults.get("speaker_kv_max_layers_raw", ""),
                defaults.get("max_text_len_raw", ""),
                defaults.get("max_caption_len_raw", ""),
                defaults.get("lora_adapter_raw", ""),
            ]
        reset_advanced_btn.click(
            _reset_advanced_settings,
            js=RESET_CONFIRM_JS,
            inputs=[],
            outputs=[
                cfg_scale_raw,
                cfg_min_t,
                cfg_max_t,
                context_kv_cache,
                truncation_factor_raw,
                rescale_k_raw,
                rescale_sigma_raw,
                speaker_kv_scale_raw,
                speaker_kv_min_t_raw,
                speaker_kv_max_layers_raw,
                max_text_len_raw,
                max_caption_len_raw,
                lora_adapter_raw,
            ],
        )

        # アコーディオン開閉状態の自動保存ハンドラ
        def _make_accordion_save_handler(acc_key: str, is_open: bool):
            def _handler():
                try:
                    c = _load_saved_config()
                    ao = c.get("accordion_open", {})
                    ao[acc_key] = is_open
                    c["accordion_open"] = ao
                    _save_config(c)
                except Exception as e:
                    print(f"[Accordion State Warning] {e}")
            return _handler

        for acc_key, acc_component in [
            ("llm_settings", acc_llm),
            ("output_settings", acc_output),
            ("audio_processing", acc_audio_proc),
            ("model_control", acc_model_ctrl),
            ("duration_speed", acc_duration),
            ("sampling", acc_sampling),
            ("advanced", acc_advanced),
        ]:
            if hasattr(acc_component, "expand"):
                acc_component.expand(_make_accordion_save_handler(acc_key, True), inputs=[], outputs=[])
            if hasattr(acc_component, "collapse"):
                acc_component.collapse(_make_accordion_save_handler(acc_key, False), inputs=[], outputs=[])




        # APIキー欄のフォーカスが外れた（入力が確定した）瞬間にGeminiモデルを自動で動的再取得してDropdownを更新
        def _on_gemini_key_blur(key, current_model):
            choices = _get_gemini_models(key)
            new_val = current_model if current_model in choices else (choices[0] if choices else "")
            return gr.update(choices=choices, value=new_val)

        gemini_api_key.blur(
            _on_gemini_key_blur,
            inputs=[gemini_api_key, gemini_model],
            outputs=[gemini_model]
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio app for Irodori-TTS with cached runtime.")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
        inbrowser=True,
        css=CUSTOM_EMOJI_PALETTE_CSS,
        allowed_paths=["D:/"],
    )


if __name__ == "__main__":
    main()
