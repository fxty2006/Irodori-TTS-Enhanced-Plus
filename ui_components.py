"""
Irodori-TTS Enhanced: UI Components (ui_components.py)
カスタム感情絵文字パレットおよびGradio UI補助コンポーネントを担う独立モジュール。
"""

from html import escape
from pathlib import Path
import gradio as gr
from irodori_tts.gradio_emoji_palette import EMOJI_PALETTE_ITEMS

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
        f"\n{''.join(buttons)}\n</div>"
    )


def build_custom_emoji_palette(textbox: gr.Textbox) -> None:
    """感情・発声制御絵文字パレットのアコーディオンを構築する"""
    with gr.Accordion("感情・発声制御絵文字パレット (クリックでカーソル位置に挿入)", open=True, elem_classes=["custom-accordion-box"]):
        gr.HTML(_custom_emoji_palette_html(textbox))


def load_theme_css() -> str:
    """webui_theme.css を読み込んでCSS文字列を返す"""
    css_path = Path(__file__).parent / "webui_theme.css"
    if css_path.exists():
        return css_path.read_text(encoding="utf-8")
    return ""
