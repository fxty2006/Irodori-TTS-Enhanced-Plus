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

CONFIG_PATH = Path("irodori_config.json")

def _load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def _save_config(config: dict) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"[Config Error] Failed to save config: {e}")

# --- カスタム感情絵文字パレット（効果名付き） ---
CUSTOM_EMOJI_PALETTE_CSS = """
.custom-emoji-palette-grid {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    align-items: flex-start;
    max-height: 200px;
    overflow-y: auto;
    padding: 8px 0;
}
.dark .custom-emoji-button {
    background: #6b7280 !important;
    border: 1px solid #9ca3af !important;
    color: #ffffff !important;
}
.dark .custom-emoji-button:hover {
    background: #9ca3af !important;
}
.custom-emoji-button {
    background: rgba(0, 0, 0, 0.05);
    border: 1px solid rgba(0, 0, 0, 0.1);
    border-radius: var(--button-small-radius, 6px);
    font-size: 13px;
    padding: 5px 10px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--body-text-color);
    transition: all 0.15s ease;
}
.custom-emoji-button:hover {
    background: rgba(0, 0, 0, 0.1);
}
#gemini-api-key input, #gemini-api-key textarea {
    -webkit-text-security: disc !important;
    text-security: disc !important;
}
/* Gradio全体の余白・パディングを高密度・コンパクトに上書き（フォントサイズ等は維持） */
.gradio-container {
    --layout-gap: 6px !important;
    --block-padding: 6px 10px !important;
    --container-padding: 8px !important;
    --form-gap-width: 6px !important;
    --panel-border-width: 1px !important;
    --checkbox-label-padding: 4px 8px !important;
    --slider-range-height: 4px !important;
    --button-large-padding: 6px 12px !important;
    --button-small-padding: 2px 6px !important;
}
.gradio-container .accordion-trigger {
    padding: 6px 10px !important;
}
.gradio-container .accordion-content {
    padding: 8px !important;
}

.gradio-container input[type="text"], 
.gradio-container input[type="number"], 
.gradio-container textarea {
    padding: 6px 10px !important;
}
.gradio-container input[type="text"], 
.gradio-container input[type="number"], 
.gradio-container textarea {
    font-size: 14px !important;
}

/* スライダー破壊CSS（.trim-slider-container等）は完全に撤廃しました */
.gradio-container .slider-input {
    padding: 4px 8px !important;
    margin-bottom: 2px !important;
}

/* Audioプレイヤー全体の高さをスリム化し、かつ横スクロールバー出現時の秒数隠れを完全防止 */
.gradio-container .audio-container {
    padding-bottom: 20px !important; /* コントロール下側に20pxのクッションを保証し、秒数の潰れ・めり込みを防止 */
}
.gradio-container .waveform-container {
    height: 48px !important; /* 波形自体の高さを48pxにスリム制限 */
    margin-bottom: 12px !important; /* 横スクロールバーが最下部に出現した際、秒数表示を上から覆い隠さないように12pxの余白を強制確保 */
}
/* 再生ボタン操作バー（.controls）の上下の無駄なデッドスペースを徹底排除 */
.gradio-container .controls {
    height: 36px !important; /* コントローラー自体の高さを36pxに制限し、再生ボタン上下の無駄な肉厚スペースを消滅 */
    padding: 0px 8px !important;
    margin-top: 0px !important; /* 波形との間の隙間をゼロにして密着 */
}

/* 各候補グループのアコーディオンを美しく囲む枠線と背景（余白を最小化） */
.candidate-group-box {
    border: 1px solid var(--border-color-accent, #3e4451) !important;
    border-radius: 8px !important;
    padding: 10px !important;
    margin-bottom: 8px !important;
    background-color: var(--block-background-fill, #1b1e24) !important;
}
/* 個別プレイヤー群（横並びGrid）のクラス指定 */
.audio-results-grid-cand {
    display: grid !important;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)) !important;
    gap: 6px !important;
}
.audio-results-grid-cand .hidden,
.gradio-container .hidden {
    display: none !important;
}
/* --- アコーディオン決定的一括強烈化CSS --- */
.dark .custom-accordion-box,
.dark .gradio-container label.custom-accordion-box {
    background-color: #1e293b !important;
    background: #1e293b !important;
    border: 2px solid #0284c7 !important;
    border-left: 8px solid #38bdf8 !important;
    border-radius: 8px !important;
    color: #ffffff !important;
    margin-top: 10px !important;
    margin-bottom: 8px !important;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.4) !important;
}

.dark .custom-accordion-box summary,
.dark .custom-accordion-box summary *,
.dark .custom-accordion-box .label-wrap,
.dark .custom-accordion-box .label-wrap *,
.dark .custom-accordion-box span {
    color: #ffffff !important;
    font-size: 15px !important;
    font-weight: 800 !important;
}

body:not(.dark) .custom-accordion-box,
body:not(.dark) .gradio-container label.custom-accordion-box {
    background-color: #e2e8f0 !important;
    background: #e2e8f0 !important;
    border: 2px solid #0284c7 !important;
    border-left: 8px solid #0284c7 !important;
    border-radius: 8px !important;
    color: #0f172a !important;
    margin-top: 10px !important;
    margin-bottom: 8px !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
}

body:not(.dark) .custom-accordion-box summary,
body:not(.dark) .custom-accordion-box .label-wrap,
body:not(.dark) .custom-accordion-box span {
    color: #0f172a !important;
    font-size: 15px !important;
    font-weight: 800 !important;
}

.dark .custom-accordion-box .accordion-content {
    background-color: #0f172a !important;
    border: 2px solid #334155 !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
    padding: 16px !important;
    margin-top: -8px !important;
    margin-bottom: 16px !important;
}

body:not(.dark) .custom-accordion-box .accordion-content {
    background-color: #ffffff !important;
    border: 2px solid #cbd5e1 !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
    padding: 16px !important;
    margin-top: -8px !important;
    margin-bottom: 16px !important;
}


/* --- カード＆見出し（共通レイアウト） --- */
.section-card {
    border-radius: 10px !important;
    padding: 12px 14px !important;
    margin-bottom: 12px !important;
    overflow: hidden !important;
}
.section-header {
    display: flex;
    align-items: center;
    margin: -12px -14px 12px -14px !important;
    padding: 8px 14px !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    color: var(--color-accent, #0284c7) !important;
    letter-spacing: 0.5px;
}
/* --- ダークモード色 --- */
.dark .section-card {
    background-color: #0b0f19 !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
}
.dark .section-header {
    background-color: #1e293b !important;
    border-bottom: 1px solid #334155 !important;
}
.dark .section-card span {
    color: #e2e8f0 !important;
}
/* --- ライトモード色 --- */
body:not(.dark) .section-card {
    background-color: #ffffff !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1 !important;
}
body:not(.dark) .section-header {
    background-color: #f1f5f9 !important;
    border-bottom: 1px solid #cbd5e1 !important;
}
/* --- 内部Gradioコンポーネントの背景透明化 --- */
.section-card .form,
.section-card .block,
.section-card .block.padded,
.section-card > div:not(.section-header) {
    background: transparent !important;
    background-color: transparent !important;
}
.dark label,
.dark label span,
.dark .label-wrap,
.dark .label-wrap span,
.dark .block-label,
.dark .block-title,
.dark [data-testid="block-info"],
.dark .slider-input label,
.dark input[type="checkbox"] + span,
.dark input[type="radio"] + span,
.dark .gr-check-radio-label {
    color: #e2e8f0 !important;
}

.gradio-container label span, 
.gradio-container .label-wrap span {
    font-weight: 700 !important;
    font-size: 13px !important;
}
.gradio-container label .info, 
.gradio-container .info {
    font-size: 12px !important;
    line-height: 1.4 !important;
    margin-top: 2px !important;
    color: var(--block-info-text-color, var(--body-text-color-subdued, inherit)) !important;
    opacity: 0.85;
}
.tag-info-box {
    background-color: var(--background-fill-secondary, rgba(0, 0, 0, 0.05)) !important;
    border: 1px solid var(--border-color-accent, #0284c7) !important;
    border-radius: 6px !important;
    padding: 8px 12px !important;
    color: var(--body-text-color, inherit) !important;
    font-size: 13px !important;
    margin: 8px 0 12px 0 !important;
}
.tag-info-box code {
    color: var(--color-accent, #0284c7) !important;
    background: var(--background-fill-primary, rgba(0, 0, 0, 0.1)) !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
    font-weight: 600;
}
.gradio-container input[type="text"], 
.gradio-container input[type="number"], 
.gradio-container textarea,
.gradio-container select,
.gradio-container .dropdown-container {
    border: 1.5px solid var(--border-color-primary, #475569) !important;
    border-radius: 6px !important;
}
.gradio-container input[type="text"]:focus, 
.gradio-container input[type="number"]:focus, 
.gradio-container textarea:focus,
.gradio-container select:focus,
.gradio-container .dropdown-container:focus-within {
    border-color: var(--color-accent, #0284c7) !important;
    box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.25) !important;
}

}
"""

_INSERT_EMOJI_ON_POINTER_DOWN = (
    "event.preventDefault();"
    "const btn=event.currentTarget;"
    "const root=btn.closest('[data-irodori-emoji-palette]');"
    "const input=root?document.querySelector(root.dataset.target):null;"
    "if(!input)return;"
    "const emoji=btn.dataset.emoji;"
    "const text=input.value||'';"
    "const focused=document.activeElement===input;"
    "const start=focused&&typeof input.selectionStart==='number'?input.selectionStart:text.length;"
    "const end=focused&&typeof input.selectionEnd==='number'?input.selectionEnd:text.length;"
    "const next=text.slice(0,start)+emoji+text.slice(end);"
    "const caret=start+emoji.length;"
    "input.value=next;"
    "input.focus({preventScroll:true});"
    "input.setSelectionRange(caret,caret);"
    "input.dispatchEvent(new Event('input',{bubbles:true}));"
    "input.dispatchEvent(new Event('change',{bubbles:true}));"
)

def _custom_textbox_selector(textbox: gr.Textbox) -> str:
    elem_id = getattr(textbox, "elem_id", None)
    root_selector = f"#{elem_id}" if elem_id else f"#component-{textbox._id}"
    return f"{root_selector} textarea, {root_selector} input:not([type='hidden'])"

def _custom_emoji_palette_html(textbox: gr.Textbox) -> str:
    from html import escape
    from irodori_tts.gradio_emoji_palette import EMOJI_PALETTE_ITEMS
    
    target = escape(_custom_textbox_selector(textbox), quote=True)
    handler = escape(_INSERT_EMOJI_ON_POINTER_DOWN, quote=True)
    buttons = []
    for item in EMOJI_PALETTE_ITEMS:
        emoji = escape(item.emoji, quote=True)
        label = escape(item.label, quote=True)
        description = escape(item.description, quote=True)
        title = escape(f"{label}: {description}", quote=True)
        buttons.append(
            f'<button type="button" class="custom-emoji-button" data-emoji="{emoji}" title="{title}" onpointerdown="{handler}">'
            f'<span>{emoji}</span><span>{label}</span>'
            '</button>'
        )
    return (
        f'<div class="custom-emoji-palette-grid" data-irodori-emoji-palette="true" data-target="{target}">'
        f"{''.join(buttons)}</div>"
    )

def build_custom_emoji_palette(textbox: gr.Textbox) -> None:
    with gr.Accordion("感情・発声制御絵文字パレット (クリックでカーソル位置に挿入)", open=True, elem_classes=["custom-accordion-box"]):
        gr.HTML(_custom_emoji_palette_html(textbox))

MAX_GRADIO_CANDIDATES = 32
GRADIO_AUDIO_COLS_PER_ROW = 8
MAX_GRADIO_CANDIDATES_LIMIT = 10
MAX_GRADIO_LINES_LIMIT = 50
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
    return list_available_runtime_precisions(device)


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


def _get_audio_duration(file_path: str) -> float:
    """音声ファイルの秒数を高速・安全に取得する"""
    try:
        if sf is not None:
            info = sf.info(file_path)
            return float(info.duration)
    except Exception:
        pass
    try:
        import wave
        with wave.open(file_path, "rb") as wf:
            return float(wf.getnframes()) / float(wf.getframerate())
    except Exception:
        pass
    return 0.0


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


def _remove_emojis(text: str) -> str:
    """テキストから既存の絵文字を削除する（日本語の句読点は保護）"""
    return re.sub(r'[\U00010000-\U0010ffff]', '', text)


# --- 外部ライブラリ非依存のGemini連携機能 ---
def _clean_llm_output(output_text: str, original_text: str) -> str:
    """LLMが出力した思考タグや不要なコードブロックを安全に除去する"""
    import re
    if not output_text:
        return ""
        
    # 1. 主要な思考プロセス用タグとその中身（思考テキスト）を丸ごと削除
    patterns = [
        r'<thought>.*?</thought>',
        r'<\|channel\|?>thought.*?(?:<channel\|?>|<\/thought>)',
        r'<\|im_start\|?>thought.*?(?:<\|im_end\|?>|<\/thought>)',
        r'<details>.*?</details>'
    ]
    for pat in patterns:
        output_text = re.sub(pat, '', output_text, flags=re.DOTALL | re.IGNORECASE)
        
    # 2. 単体で残ってしまったゴミタグ（XML/HTML風タグ）を一括除去
    output_text = re.sub(r'<\/?[a-zA-Z_0-9|:|#\-]+>', '', output_text)
    
    # 3. 前後の空白トリミング
    cleaned = output_text.strip()
    original_cleaned = original_text.strip()
    
    # 4. 送信前後の状態比較による、安全なコードブロックの剥ぎ取り
    if cleaned.startswith("```") and not original_cleaned.startswith("```"):
        cleaned = re.sub(r'^```[a-zA-Z0-9-]*\n?', '', cleaned)
    if cleaned.endswith("```") and not original_cleaned.endswith("```"):
        cleaned = re.sub(r'\n?```$', '', cleaned)
        
    return cleaned.strip()

def _add_emojis_with_gemini(llm_type: str, api_key: str, model_name: str, text: str, progress=gr.Progress(track_tqdm=True)) -> str:
    """Gemini APIまたはローカルOllamaを叩いて絵文字を付与する（リアルタイム進行表示付き）"""
    import urllib.request
    import urllib.error
    if not text.strip():
        return text

    progress(0.05, desc="[LLM] 設定の検証と保存中...")
        
    # 設定ファイルへ即座に自動保存（トリガー1：絵文字付与時）
    try:
        cfg = _load_config()
        cfg["llm_type"] = llm_type
        cfg["gemini_api_key"] = str(api_key).strip()  # APIキーも自動保存
        if llm_type == "Ollama (Local)":
            cfg["ollama_model"] = model_name
        else:
            cfg["gemini_model"] = model_name
        _save_config(cfg)
    except Exception as e:
        print(f"[Config Error] Failed to save config on Add Emojis: {e}")
    
    cleaned_text = _remove_emojis(text)
    
    # ★ プロンプトを定義（役割定義、配置ルール、具体例の追加）
    prompt_text = (
        "あなたはプロの音響監督であり、声優への演技指導を行う専門家です。\n"
        "以下のテキストの各行に、Irodori-TTS（音声合成）の感情や発声スタイルを制御するための絵文字を追加してください。\n\n"
        "【厳守事項】\n"
        "1. 元の言葉、句読点、改行の位置、全体の行数は一切変更しないでください。\n"
        "2. 以下の【使用可能な絵文字リスト】にある絵文字「のみ」を使用してください。天気や顔文字などリスト外の絵文字はシステムエラーになるため絶対に使用禁止です。\n"
        "3. 絵文字は「声のトーンの変化」や「息継ぎ（間）」を表す制御記号として扱います。文末、句読点の後、意味の切れ目などに配置してください。\n"
        "4. 過剰な装飾は不自然な音声になります。1文につき絵文字は最大でも1〜3個程度に留め、平坦な文章（ニュース等）には無理に感情の絵文字を入れず「⏸️(間)」や「😮‍💨(息継ぎ)」のみを使用してください。\n\n"
        "【使用可能な絵文字リスト】\n"
        "👂(囁き/耳元の音)、😮‍💨(吐息/溜息/寝息)、⏸️(間/沈黙)、🤭(笑い/くすくす)、🥵(喘ぎ/うめき声)、📢(エコー/リバーブ)、"
        "😏(からかう/甘える)、🥺(声を震わせる/自信なげ)、🌬️(息切れ/荒い息遣い)、😮(息をのむ)、👅(舐める音/咀嚼音/水音)、"
        "💋(リップノイズ)、🫶(優しく)、😭(嗚咽/泣き声/悲しみ)、😱(悲鳴/絶叫)、😪(眠そう/気だるげ)、⏩(早口/急いで)、"
        "📞(電話越し/スピーカー越し)、🐢(ゆっくりと)、🥤(唾を飲み込む音)、🤧(咳き込み/くしゃみ/咳払い)、😒(舌打ち)、"
        "😰(慌てて/動揺/緊張/どもり)、😆(喜び)、😠(怒り/不満)、😲(驚き/感嘆)、🥱(あくび)、😖(苦しげに)、😟(心配そうに)、"
        "🫣(恥ずかしそうに/照れながら)、🙄(呆れたように)、😊(楽しげに/嬉しそうに)、👌(相槌/頷く音)\n\n"
        "【出力例（必ずこのテイストに従うこと）】\n"
        "入力：今日26日は、前線や低気圧の影響で西から雨の範囲が広がり、九州や四国などで局地的に激しい雨が降るでしょう。\n"
        "出力：今日26日は、⏸️前線や低気圧の影響で西から雨の範囲が広がり、⏸️九州や四国などで局地的に激しい雨が降るでしょう。😮‍💨\n\n"
        "入力：ちょっと待ってよ！なんでそんなこと言うの？私,信じてたのに…\n"
        "出力：ちょっと待ってよ！😲なんでそんなこと言うの？😠私、信じてたのに…😭\n\n"
        "入力：あのね、私、ずっと前からあなたのことが……\n"
        "出力：あのね、⏸️私、🫣ずっと前からあなたのことが……🥺\n\n"
        f"テキスト:\n{cleaned_text}"
    )
    
    # 1. Ollama (Local) の処理
    if llm_type == "Ollama (Local)":
        progress(0.15, desc=f"[Ollama] ローカルサーバーへ疎通確認中（モデル: {model_name}）...")
        url = "http://localhost:11434/api/generate"
        
        # 実行直前の疎通確認 (Ollama未起動時のフリーズ防止)
        try:
            check_req = urllib.request.Request("http://localhost:11434")
            with urllib.request.urlopen(check_req, timeout=1.5) as _:
                pass
        except Exception:
            print("[Ollama API エラー] ローカルのOllamaサーバーに接続できません。未起動の可能性があります。")
            gr.Warning("Ollamaが起動していないか、接続できません。ローカルでOllamaを起動してください。")
            return text

        payload = {
            "model": model_name,
            "prompt": prompt_text,
            "stream": False,
            "options": {
                "temperature": 0.4
            }
        }
        
        print(f"\n[Ollama API] --- 絵文字自動付与処理 開始 (ローカル) ---")
        print(f"[Ollama API] 使用モデル: {model_name}")
        print(f"[Ollama API] 入力テキスト文字数: {len(text)} 文字")
        
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        
        try:
            progress(0.30, desc=f"[Ollama] リクエスト送信完了。モデル推論中（大型モデルは少々お待ちください）...")
            print("[Ollama API] ローカルサーバーへリクエスト送信中 (タイムアウト制限: 180秒)...")
            with urllib.request.urlopen(req, timeout=180.0) as response:
                progress(0.80, desc="[Ollama] レスポンス受信成功。データ解析中...")
                res_body = response.read().decode('utf-8')
                result = json.loads(res_body)
                
                print(f"[Ollama API] レスポンス受信成功。生データ:\n{res_body}\n")
                
                output_text = result.get('response')
                if not output_text:
                    print("[Ollama API エラー] 応答データ内に 'response' キーが見つかりません。")
                    gr.Warning("Ollama: レスポンスが空でした。元のテキストを返却します。")
                    return text
                    
                # 思考タグ・コードブロックの安全クリーンアップ適用
                progress(0.90, desc="[Ollama] 思考タグ除去および絵文字整合性を検証中...")
                output_text = _clean_llm_output(output_text, cleaned_text)
                print(f"[Ollama API] 絵文字付与成功。出力テキスト文字数: {len(output_text)} 文字")
                print(f"[Ollama API] -----------------------------------------\n")
                progress(1.0, desc="[Ollama] 絵文字付与完了！")
                gr.Info("Ollama (ローカルLLM) による絵文字付与が完了しました。")
                return output_text
                
        except Exception as e:
            print(f"[Ollama API 接続エラー] 例外発生: {str(e)}")
            gr.Warning(f"Ollama接続エラー: {str(e)}\nローカルでOllamaが起動し、モデルがインストールされているか確認してください。")
            return text
            
    # 2. Gemini API の処理
    else:
        if not api_key:
            print("[Gemini API 警告] APIキーが指定されていません。処理をスキップします。")
            gr.Warning("LLM SettingsでAPIキーの入力が必要です。")
            return text
            
        progress(0.15, desc=f"[Gemini] Google AI Studio へ接続準備中（モデル: {model_name}）...")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        
        # === 安全ブロックの完全解除 (BLOCK_NONE) ===
        payload = {
            "contents": [{
                "parts": [{"text": prompt_text}]
            }],
            "generationConfig": {
                "temperature": 0.4
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"}
            ]
        }
        
        # CMDロギング: 処理開始
        masked_key = api_key[:6] + "..." + api_key[-4:] if len(api_key) > 10 else "INVALID_KEY"
        print(f"\n[Gemini API] --- 絵文字自動付与処理 開始 ---")
        print(f"[Gemini API] 使用モデル: {model_name}")
        print(f"[Gemini API] 使用APIキー: {masked_key}")
        print(f"[Gemini API] 入力テキスト文字数: {len(text)} 文字")
        
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        
        try:
            progress(0.35, desc=f"[Gemini] APIサーバーへリクエスト送信中（推論待機中）...")
            print("[Gemini API] APIサーバーへリクエスト送信中 (タイムアウト制限: 30秒)...")
            with urllib.request.urlopen(req, timeout=30.0) as response:
                progress(0.80, desc="[Gemini] レスポンス受信成功。データ解析中...")
                res_body = response.read().decode('utf-8')
                result = json.loads(res_body)
                
                print(f"[Gemini API] レスポンス受信成功。生データ:\n{res_body}\n")
                
                candidates = result.get('candidates')
                if not candidates:
                    print("[Gemini API エラー] 応答データ内に 'candidates' キーが見つかりません。")
                    gr.Warning("Gemini API: 応答候補が空でした。元のテキストを返却します。")
                    return text
                    
                candidate = candidates[0]
                finish_reason = candidate.get('finishReason', 'UNKNOWN')
                print(f"[Gemini API] 終了ステータス (finishReason): {finish_reason}")
                
                content = candidate.get('content')
                if not content:
                    print(f"[Gemini API エラー] contentキーが存在しません。生成がスキップされました。理由: {finish_reason}")
                    gr.Warning(f"Gemini API: コンテンツ生成がスキップされました (理由: {finish_reason})")
                    return text
                    
                parts = content.get('parts')
                if not parts or not parts[0].get('text'):
                    print("[Gemini API エラー] content.parts 内に有効なテキストデータが見つかりません。")
                    return text
                    
                progress(0.90, desc="[Gemini] 思考タグ除去および絵文字整合性を検証中...")
                output_text = parts[0]['text'].strip()
                # 思考タグ・コードブロックの安全クリーンアップ適用
                output_text = _clean_llm_output(output_text, cleaned_text)
                print(f"[Gemini API] 絵文字付与成功。出力テキスト文字数: {len(output_text)} 文字")
                print(f"[Gemini API] -----------------------------------------\n")
                progress(1.0, desc="[Gemini] 絵文字付与完了！")
                gr.Info(f"Gemini API ({model_name}) による絵文字付与が完了しました。")
                return output_text
                
        except urllib.error.HTTPError as e:
            error_msg = e.read().decode('utf-8')
            print(f"[Gemini API HTTPエラー] ステータスコード: {e.code}")
            print(f"[Gemini API HTTPエラー詳細]:\n{error_msg}\n")
            if e.code == 503:
                gr.Warning(f"Gemini API一時過負荷 (503): {model_name} は現在Google側で需要集中しています。gemini-3.5-flash などの別モデルをお試しください。")
            else:
                gr.Warning(f"Gemini APIエラー ({e.code}): 通信に失敗しました。詳細はCMDを確認してください。")
            return text
            
        except Exception as e:
            print(f"[Gemini API 接続エラー] 例外発生: {str(e)}")
            gr.Warning(f"通信エラー: {str(e)}")
            return text

def _trim_silence(audio_tensor: torch.Tensor, threshold: float = 0.001, margin_ms: float = 20, sample_rate: int = 44100) -> torch.Tensor:
    import torch
    # threshold が 0 以下の場合はトリミングを無効化（元音声をそのまま返す）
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
    
    # 閾値を超えた最初・最後のサンプル位置
    orig_start = int(nonzero[0].item())
    orig_end = int(nonzero[-1].item()) + 1

    # マージン（前後の安全余白）をサンプル数に変換
    margin_samples = int(sample_rate * margin_ms / 1000)
    total_len = audio_tensor.shape[-1]
    start_idx = max(0, orig_start - margin_samples)
    end_idx = min(total_len, orig_end + margin_samples)

    # スライスして複製（元テンソルを壊さない）
    if audio_tensor.ndim > 1:
        result = audio_tensor[:, start_idx:end_idx].clone()
    else:
        result = audio_tensor[start_idx:end_idx].clone()

    # トリム境界の頭部フェードインのみ適用（末尾フェードは語尾フェードアウト設定に一任・集約）
    front_fade_len = orig_start - start_idx
    if front_fade_len > 0:
        fade_in = torch.linspace(0.0, 1.0, front_fade_len, device=result.device, dtype=result.dtype)
        if result.ndim > 1:
            result[:, :front_fade_len] *= fade_in
        else:
            result[:front_fade_len] *= fade_in

    return result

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
        raise ValueError("Text input is empty.")

    requested_candidates = int(num_candidates)
    if requested_candidates <= 0:
        raise ValueError("num_candidates must be >= 1.")
    if requested_candidates > MAX_GRADIO_CANDIDATES:
        raise ValueError(f"num_candidates must be <= {MAX_GRADIO_CANDIDATES}.")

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

    ref_wav_paths = _resolve_ref_wavs(uploaded_audio=uploaded_audio)

    runtime, reloaded = get_cached_runtime(runtime_key)
    stdout_log(f"[gradio] runtime: {'reloaded' if reloaded else 'reused'}")

    effective_no_ref = not ref_wav_paths or not runtime.model_cfg.use_speaker_condition_resolved
    if effective_no_ref:
        ref_wav_paths = []

    # 決定事項1: 参照音声もキャプションもない場合のみ警告中断（いずれかの行に [caption: ...] があれば許可）
    has_any_inline_caption = any('[caption:' in t.lower() for t in input_texts)
    if effective_no_ref and not caption_value and not has_any_inline_caption:
        raise gr.Error("参照音声（Reference Audio）またはVoice Designキャプションのいずれかを指定してください。")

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

    # 参照音声のファイル名を取得（拡張子なし）— %filename% タグ用
    ref_audio_stem = ""
    if ref_wav_paths:
        ref_audio_stem = Path(ref_wav_paths[0]).stem
    elif uploaded_audio:
        if isinstance(uploaded_audio, (list, tuple)):
            if len(uploaded_audio) > 0 and uploaded_audio[0]:
                ref_audio_stem = Path(str(uploaded_audio[0])).stem
        else:
            ref_audio_stem = Path(str(uploaded_audio)).stem
    
    # 指定された設定を設定ファイルに記憶
    cfg = _load_config()
    cfg["checkpoint"] = str(checkpoint).strip()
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
        trimmed_audios_list.append(trimmed_audio)
        
        # トリミング後の音声に対して指定の前後無音を追加
        padded_audio = trimmed_audio.float()
        if num_front_frames > 0:
            front_silence = torch.zeros(padded_audio.shape[0], num_front_frames, dtype=padded_audio.dtype, device=padded_audio.device)
            padded_audio = torch.cat([front_silence, padded_audio], dim=1)
        if num_back_frames > 0:
            back_silence = torch.zeros(padded_audio.shape[0], num_back_frames, dtype=padded_audio.dtype, device=padded_audio.device)
            padded_audio = torch.cat([padded_audio, back_silence], dim=1)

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
            print(f"\n[WAV Merger] --- STARTING MERGE PROCESS FOR CANDIDATE {c_idx + 1} ---")
            try:
                audio_data_list = []
                merge_silence_front_frames = int(float(merge_silence_front_sec) * result.sample_rate) if merge_silence_front_sec else 0
                merge_silence_frames = int(float(merge_silence_sec) * result.sample_rate) if merge_silence_sec else 0
                merge_silence_back_frames = int(float(merge_silence_back_sec) * result.sample_rate) if merge_silence_back_sec else 0
                
                for idx, trimmed_audio in enumerate(merge_candidates):
                    # メモリ上のトリミング済みデータをNumPy配列に変換して結合（個別余白の間延び防止）
                    audio_cpu = trimmed_audio.detach().to(device="cpu", dtype=torch.float32)
                    data = audio_cpu.squeeze(0).numpy() if audio_cpu.shape[0] == 1 else audio_cpu.T.numpy()
                    
                    # 1番目の音声の先頭にマージ先頭無音を付加
                    if idx == 0 and merge_silence_front_frames > 0:
                        front_silence = np.zeros(merge_silence_front_frames, dtype=data.dtype) if data.ndim == 1 else np.zeros((merge_silence_front_frames, data.shape[1]), dtype=data.dtype)
                        audio_data_list.append(front_silence)
                    
                    # 中間の繋ぎ目にマージ中間無音を挿入
                    if idx > 0 and merge_silence_frames > 0:
                        silence_arr = np.zeros(merge_silence_frames, dtype=data.dtype) if data.ndim == 1 else np.zeros((merge_silence_frames, data.shape[1]), dtype=data.dtype)
                        audio_data_list.append(silence_arr)
                        
                    audio_data_list.append(data)
                    
                    # 最後の音声の末尾にマージ末尾無音を付加
                    if idx == len(merge_candidates) - 1 and merge_silence_back_frames > 0:
                        back_silence = np.zeros(merge_silence_back_frames, dtype=data.dtype) if data.ndim == 1 else np.zeros((merge_silence_back_frames, data.shape[1]), dtype=data.dtype)
                        audio_data_list.append(back_silence)
                
                merged_data = np.concatenate(audio_data_list)
                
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
                
                # soundfileが利用可能な場合はsf.write、利用不可の場合はtorchaudioによるファイル書き出し
                if sf:
                    sf.write(merged_path, merged_data, result.sample_rate)
                else:
                    import torchaudio
                    merged_tensor = torch.from_numpy(merged_data)
                    if merged_tensor.ndim == 1:
                        merged_tensor = merged_tensor.unsqueeze(0)
                    else:
                        merged_tensor = merged_tensor.T
                    torchaudio.save(str(merged_path), merged_tensor, result.sample_rate)
                    
                merged_wav_path = str(merged_path)
                print(f"[WAV Merger] SUCCESS: Successfully merged {len(merge_candidates)} files into: {output_filename}")
            except Exception as e:
                print(f"[WAV Merger ERROR] FAILED during merge process for candidate {c_idx + 1}. Error details: {e}")
        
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
    audio_updates = [gr.update(value=None, visible=False) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT * MAX_GRADIO_LINES_LIMIT)]
    
    # 生成された音声を正しい2次元インデックス位置にマッピング
    for i, out_path in enumerate(all_out_paths):
        l_idx = i // cand_count
        c_idx = i % cand_count
        if c_idx < MAX_GRADIO_CANDIDATES_LIMIT and l_idx < MAX_GRADIO_LINES_LIMIT:
            flat_idx = c_idx * MAX_GRADIO_LINES_LIMIT + l_idx
            audio_updates[flat_idx] = gr.update(value=out_path, visible=True)
            
    # 2. マージプレイヤーの更新情報リスト (MAX_GRADIO_CANDIDATES_LIMIT 個分)
    merged_updates = [gr.update(value=None, visible=False) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT)]
    for c_idx, m_path in enumerate(merged_wav_paths):
        if c_idx < MAX_GRADIO_CANDIDATES_LIMIT:
            merged_updates[c_idx] = gr.update(value=m_path, visible=True)
            
    # 3. 各アコーディオンの表示・非表示の更新情報 (MAX_GRADIO_CANDIDATES_LIMIT 個分)
    group_updates = []
    for c in range(MAX_GRADIO_CANDIDATES_LIMIT):
        if c < cand_count:
            group_updates.append(gr.update(visible=True))
        else:
            group_updates.append(gr.update(visible=False))

    progress(1.0, desc="[完了] 音声生成が完了しました！")
    return (*audio_updates, *merged_updates, *group_updates, detail_text, timing_text)


def _clear_previous_audios():
    """Generateボタン押下時に直ちに前回の古いプレイヤーを全画面から消去（非表示・クリア）する"""
    cleared_audios = [gr.update(value=None, visible=False) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT * MAX_GRADIO_LINES_LIMIT)]
    cleared_merged = [gr.update(value=None, visible=False) for _ in range(MAX_GRADIO_CANDIDATES_LIMIT)]
    cleared_groups = [gr.update(visible=(c == 0)) for c in range(MAX_GRADIO_CANDIDATES_LIMIT)]
    return (*cleared_audios, *cleared_merged, *cleared_groups)


def _clear_runtime_cache() -> str:
    clear_cached_runtime()
    return "cleared loaded model from memory"


def _select_output_dir(current_dir: str) -> str:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    selected_dir = filedialog.askdirectory(title="保存先フォルダを選択", initialdir=current_dir if current_dir else None)
    root.destroy()
    return selected_dir if selected_dir else current_dir


def build_ui() -> gr.Blocks:
    config = _load_config()
    default_api_key = config.get("gemini_api_key", "")
    default_llm_type = config.get("llm_type", "Gemini API")
    default_gemini_model = config.get("gemini_model", "gemini-1.5-flash")
    default_ollama_model = config.get("ollama_model", "")
    default_checkpoint = config.get("checkpoint", _default_checkpoint())
    default_model_device = _default_model_device()
    default_codec_device = _default_codec_device()
    device_choices = list_available_runtime_devices()
    model_precision_choices = _precision_choices_for_device(default_model_device)
    codec_precision_choices = _precision_choices_for_device(default_codec_device)

    with gr.Blocks(title="Irodori-TTS Gradio") as demo:
        gr.Markdown("# Irodori-TTS Inference (Cached Runtime)")
        gr.Markdown("**機能:** テキスト入力欄に複数行で入力すると、各行が独立した生成リクエストとして連続実行されます。")

        with gr.Accordion("LLM Settings (Emoji Support)", open=False, elem_classes=["custom-accordion-box"]):
            import os
            
            # --- Geminiモデルの動的取得（最新バージョン優先ソート） ---
            def _get_gemini_models(api_key: str) -> list[str]:
                import urllib.request
                import json
                import re
                key_str = str(api_key).strip()
                default_list = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.5-pro"]
                if not key_str:
                    return default_list
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key_str}"
                    req = urllib.request.Request(url, method="GET")
                    with urllib.request.urlopen(req, timeout=8.0) as response:
                        res = json.loads(response.read().decode('utf-8'))
                        gemini_models = []
                        for m in res.get('models', []):
                            methods = m.get('supportedGenerationMethods', [])
                            if 'generateContent' in methods:
                                name = m.get('name', '').split('/')[-1]
                                if name.startswith("gemini-"):
                                    gemini_models.append(name)
                        if not gemini_models:
                            return default_list
                        
                        def _model_sort_key(name: str):
                            special_keywords = ['image', 'vision', 'tts', 'transcribe', 'embedding', 'robotics', 'computer-use', 'customtools', 'aqa', 'banana', 'omni']
                            is_special = any(k in name.lower() for k in special_keywords)
                            
                            name_lower = name.lower()
                            if 'latest' in name_lower:
                                ver_tuple = (3, 99, 0)
                            else:
                                m = re.search(r'gemini[^\d]*(\d+(?:\.\d+)*)', name_lower)
                                if m:
                                    parts = [int(p) for p in m.group(1).split('.')]
                                    while len(parts) < 3:
                                        parts.append(0)
                                    ver_tuple = tuple(parts[:3])
                                else:
                                    ver_tuple = (0, 0, 0)
                                    
                            type_priority = 0
                            if 'flash-lite' in name_lower:
                                type_priority = 2
                            elif 'flash' in name_lower:
                                type_priority = 3
                            elif 'pro' in name_lower:
                                type_priority = 1
                                
                            return (not is_special, ver_tuple, type_priority, name)

                        return sorted(list(set(gemini_models)), key=_model_sort_key, reverse=True)
                except Exception as e:
                    print(f"[Gemini API Error] Failed to list models via HTTP: {e}")
                    return default_list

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
            if initial_ollama_choices:
                if default_ollama_model in initial_ollama_choices:
                    active_ollama_model = default_ollama_model
                else:
                    active_ollama_model = initial_ollama_choices[0]
            else:
                initial_ollama_choices = ["⚠️ Ollama未起動 (ローカルで起動してください)"]
                active_ollama_model = initial_ollama_choices[0]

            # 初期起動時のGemini最新モデル動的検出
            initial_gemini_choices = _get_gemini_models(default_api_key)
            if default_gemini_model in initial_gemini_choices:
                active_gemini_model = default_gemini_model
            else:
                active_gemini_model = initial_gemini_choices[0] if initial_gemini_choices else "gemini-3.5-flash"

            gemini_api_key = gr.Textbox(
                label="Gemini API Key",
                placeholder="Google AI Studioで取得したAPIキーを入力してください",
                type="text",
                value=default_api_key if default_api_key else os.environ.get("GEMINI_API_KEY", ""),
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

        with gr.Accordion("Output Settings", open=False, elem_classes=["custom-accordion-box"]):
            import os
            default_out_dir = config.get("output_dir")
            if not default_out_dir:
                default_out_dir = os.environ.get("IRODORI_OUTPUT_DIR", "outputs")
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
                value=config.get("filename_pattern", ""),
                placeholder="例: %date%_%time%_%filename%",
                elem_id="filename-pattern-input"
            )
            gr.HTML("""
            <div class="tag-info-box">
                📝 <b>使用可能タグ:</b> <code>%date%</code> (日付 YYYY-MM-DD) / <code>%time%</code> (時刻 HH-mm-SS) / <code>%filename%</code> (参照音声名)<br>
                — 空欄時は <code>irodori_連番.wav</code>、パターン指定時は <code>irodori_{パターン}_連番.wav</code> で出力されます。
            </div>
            """)

            # 語尾フェードアウト設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">🎵 語尾フェードアウト設定</div>')
                tail_fade_enabled = gr.Checkbox(
                    label="語尾フェードアウトを有効にする",
                    value=config.get("tail_fade_enabled", True),
                    info="ONにすると公式カット後のセリフ末尾に指定秒数の直線フェードアウトを適用します。"
                )
                tail_margin_seconds = gr.Slider(
                    label="フェードアウト長 (秒)",
                    value=0.25,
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
                            value=config.get("trim_threshold", 0.001),
                            minimum=0.0,
                            maximum=0.01,
                            step=0.0005,
                            show_label=False
                        )
                    with gr.Column(scale=1):
                        gr.HTML('<label style="font-weight:700; font-size:13px; margin-bottom:2px; color:inherit;">トリムマージン (ms)</label><div style="font-size:12px; opacity:0.85; margin-bottom:6px;">トリム後に前後に残す安全余白（ミリ秒）。この区間はフェードイン/アウトで滑らかに処理される。</div>')
                        trim_margin_ms = gr.Slider(
                            value=config.get("trim_margin_ms", 20),
                            minimum=0,
                            maximum=200,
                            step=5,
                            show_label=False
                        )
                            
            # 個別ファイル用無音設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">📄 個別ファイル用無音設定</div>')
                with gr.Row():
                    pad_silence_front_sec = gr.Number(
                        label="前部無音追加 (秒)",
                        value=config.get("pad_silence_front_sec", 0.0),
                        minimum=0.0,
                        step=0.1,
                        info="書き出す個別音声ファイルの先頭に付加する無音秒数。"
                    )
                    pad_silence_back_sec = gr.Number(
                        label="後部無音追加 (秒)",
                        value=config.get("pad_silence_back_sec", 0.0),
                        minimum=0.0,
                        step=0.1,
                        info="書き出す個別音声ファイルの末尾に付加する無音秒数。"
                    )

            # Mergeファイル用無音設定カード
            with gr.Group(elem_classes=["section-card"]):
                gr.HTML('<div class="section-header">🔗 Mergeファイル用無音設定</div>')
                with gr.Row():
                    merge_silence_front_sec = gr.Number(
                        label="マージ先頭無音 (秒)",
                        value=config.get("merge_silence_front_sec", 0.0),
                        minimum=0.0,
                        step=0.1,
                        info="結合音声全体の最初（先頭）に付加する無音秒数。"
                    )
                    merge_silence_sec = gr.Number(
                        label="マージ中間無音 (秒)",
                        value=config.get("merge_silence_sec", 0.5),
                        minimum=0.0,
                        step=0.1,
                        info="結合音声の各行の繋ぎ目（間）に挿入する無音秒数。"
                    )
                    merge_silence_back_sec = gr.Number(
                        label="マージ末尾無音 (秒)",
                        value=config.get("merge_silence_back_sec", 0.0),
                        minimum=0.0,
                        step=0.1,
                        info="結合音声全体の最後（末尾）に付加する無音秒数。"
                    )

        with gr.Accordion("モデル読み込み制御 (Model Load/Unload Control)", open=False, elem_classes=["custom-accordion-box"]):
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
                model_precision = gr.Dropdown(label="Model Precision", choices=model_precision_choices, value=model_precision_choices[0], scale=1)
                codec_device = gr.Dropdown(label="Codec Device", choices=device_choices, value=default_codec_device, scale=1)
                codec_precision = gr.Dropdown(label="Codec Precision", choices=codec_precision_choices, value=codec_precision_choices[0], scale=1)
                enable_watermark = gr.State(False)

            with gr.Row():
                load_model_btn = gr.Button("Load Model")
                clear_cache_btn = gr.Button("Unload Model")
                clear_cache_msg = gr.Textbox(label="Model Status", interactive=False, lines=2)

        text = gr.Textbox(
            label="Text (Enter one sentence/phrase per line)",
            lines=8,
            elem_id="irodori-text-input"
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
            value=config.get("caption", ""),
            info="声質や話し方を自然言語で指定できます。1行なら全行共通、複数行ならテキスト各行に対応して個別に適用されます。"
        )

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

        with gr.Accordion("Duration & Speed Settings", open=False, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                seconds_raw = gr.Textbox(
                    label="Seconds (手動秒数指定, 空欄=自動推定)",
                    value=config.get("seconds_raw", ""),
                    placeholder="空欄推奨 (自動推定)",
                    scale=1,
                    info="指定した秒数に強制します。空欄の場合はテキスト長から自動計算されます。"
                )
                duration_scale = gr.Slider(
                    label="Duration Scale (話速倍率)",
                    minimum=0.5,
                    maximum=1.5,
                    value=config.get("duration_scale", 1.0),
                    step=0.01,
                    scale=2,
                    info="1.0が標準。数値を小さくすると早口に、大きくするとゆっくりになります。"
                )

        with gr.Accordion("Sampling", open=True, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                num_steps = gr.Slider(
                    label="Num Steps (生成ステップ数)",
                    minimum=1,
                    maximum=120,
                    value=config.get("num_steps", 40),
                    step=1,
                    info="通常モデル: 40, MeanFlowモデル(-MF): 4"
                )
                num_candidates = gr.Slider(
                    label="Num Candidates (Per Line)",
                    minimum=1,
                    maximum=MAX_GRADIO_CANDIDATES,
                    value=config.get("num_candidates", 1),
                    step=1
                )
                seed_raw = gr.Textbox(label="Seed (blank=random)", value="")
            with gr.Row():
                t_schedule_mode = gr.Dropdown(
                    label="Time Schedule",
                    choices=["linear", "sway"],
                    value=config.get("t_schedule_mode", "linear")
                )
                sway_coeff = gr.Slider(
                    label="Sway Coeff",
                    minimum=-1.0,
                    maximum=1.5,
                    value=config.get("sway_coeff", -1.0),
                    step=0.1
                )
            with gr.Row():
                cfg_guidance_mode = gr.Dropdown(
                    label="CFG Guidance Mode",
                    choices=["independent", "joint", "alternating"],
                    value=config.get("cfg_guidance_mode", "independent")
                )
                cfg_scale_text = gr.Slider(label="CFG Scale Text", minimum=0.0, maximum=10.0, value=config.get("cfg_scale_text", 3.0), step=0.1)
                cfg_scale_caption = gr.Slider(label="CFG Scale Caption", minimum=0.0, maximum=10.0, value=config.get("cfg_scale_caption", 3.0), step=0.1)
                cfg_scale_speaker = gr.Slider(label="CFG Scale Speaker", minimum=0.0, maximum=10.0, value=config.get("cfg_scale_speaker", 5.0), step=0.1)

        with gr.Accordion("Advanced (Optional)", open=False, elem_classes=["custom-accordion-box"]):
            cfg_scale_raw = gr.Textbox(label="CFG Scale Override", value="")
            with gr.Row():
                cfg_min_t = gr.Number(label="CFG Min t", value=0.5)
                cfg_max_t = gr.Number(label="CFG Max t", value=1.0)
                context_kv_cache = gr.Checkbox(label="Context KV Cache", value=True)
            with gr.Row():
                truncation_factor_raw = gr.Textbox(label="Truncation Factor", value="")
                rescale_k_raw = gr.Textbox(label="Rescale k", value="")
                rescale_sigma_raw = gr.Textbox(label="Rescale sigma", value="")
            with gr.Row():
                speaker_kv_scale_raw = gr.Textbox(label="Speaker KV Scale", value="")
                speaker_kv_min_t_raw = gr.Textbox(label="Speaker KV Min t", value="0.9")
                speaker_kv_max_layers_raw = gr.Textbox(label="Speaker KV Max Layers", value="")
            with gr.Row():
                max_text_len_raw = gr.Textbox(label="Max Text Length (optional)", value="")
                max_caption_len_raw = gr.Textbox(label="Max Caption Length (optional)", value="")
                lora_adapter_raw = gr.Textbox(label="LoRA Adapter Directory (optional)", value="")

        generate_btn = gr.Button("Generate", variant="primary")

        group_cols: list[gr.Accordion] = []
        out_audios: list[gr.Audio] = []
        merged_audios: list[gr.Audio] = []

        # 候補（バッチ）ごとのアコーディオン枠組み
        for c in range(MAX_GRADIO_CANDIDATES_LIMIT):
            # 起動時はバッチ 01（c == 0）だけ表示、それ以外は非表示。バッチ 01 は最初から展開(open=True)
            with gr.Accordion(label=f"バッチ {c + 1:02d} 系列", open=(c == 0), visible=(c == 0), elem_classes=["custom-accordion-box", "candidate-group-box"]) as group_col:
                # 1. 個別プレイヤー群（横並びGrid）
                with gr.Column(elem_classes=["audio-results-grid-cand"]):
                    for l in range(MAX_GRADIO_LINES_LIMIT):
                        out_audios.append(
                            gr.Audio(
                                label=f"Generated Audio (バッチ {c + 1:02d}, 行 {l + 1:02d})",
                                type="filepath",
                                interactive=False,
                                visible=False
                            )
                        )
                # 2. その系列のマージプレイヤー（横幅いっぱい）
                merged_audios.append(
                    gr.Audio(
                        label=f"Merged Audio (バッチ {c + 1:02d} 全行結合)",
                        type="filepath",
                        interactive=False,
                        visible=False
                    )
                )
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
                enable_watermark, text, caption, accumulated_ref_state, seconds_raw, duration_scale,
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
            ],
            outputs=[*out_audios, *merged_audios, *group_cols, out_log, out_timing],
        )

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

        # UIロード時にツールチップ設定、およびAPIキー入力欄のパスワード保存プロンプト抑制をJSで注入
        tooltip_js = """
        () => {
            const dirEl = document.querySelector('#output-dir-input textarea');
            if (dirEl) {
                dirEl.title = "【保存先フォルダで使えるプレースホルダー】\\n" +
                              "・%date% : 日付 (YYYY-MM-DD 形式)\\n" +
                              "・%time% : 時間 (hh-mm-ss 形式)\\n" +
                              "・%YYYY% : 4桁の西暦\\n" +
                              "・%MM% : 2桁の月\\n" +
                              "・%DD% : 2桁の日\\n" +
                              "・%hh% : 2桁の時\\n" +
                              "・%mm% : 2桁の分\\n" +
                              "・%ss% : 2桁の秒";
            }
            const patEl = document.querySelector('#filename-pattern-input textarea');
            if (patEl) {
                patEl.title = "【ファイル名で使えるプレースホルダー】\\n" +
                              "・%date% : 日付 (YYYY-MM-DD 形式)\\n" +
                              "・%time% : 時間 (hh-mm-ss 形式)\\n" +
                              "・%num%  : 連番 (3桁の数字。例: 001)\\n\\n" +
                              "※%num%を指定していない場合、複数行生成時のみ自動的に末尾に連番が付与され、上書きを防止します。";
            }
            const keyEl = document.querySelector('#gemini-api-key input');
            if (keyEl) {
                keyEl.setAttribute('autocomplete', 'new-password');
            }
        }
        """
        select_dir_btn.click(
            _select_output_dir,
            inputs=[output_dir_input],
            outputs=[output_dir_input]
        )


        # 起動時に自動記憶されたSampling設定を復元する
        def _restore_saved_settings():
            cfg = _load_config()
            return [
                cfg.get("num_steps", 40),
                cfg.get("num_candidates", 1),
                cfg.get("seed_raw", ""),
                cfg.get("cfg_guidance_mode", "independent"),
                cfg.get("cfg_scale_text", 3.0),
                cfg.get("cfg_scale_speaker", 5.0),
                cfg.get("trim_threshold", 0.001),
                cfg.get("trim_margin_ms", 20),
                cfg.get("tail_fade_enabled", True),
            ]

        demo.load(
            fn=_restore_saved_settings,
            js=tooltip_js,
            outputs=[
                num_steps,
                num_candidates,
                seed_raw,
                cfg_guidance_mode,
                cfg_scale_text,
                cfg_scale_speaker,
                trim_threshold,
                trim_margin_ms,
                tail_fade_enabled,
            ]
        )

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