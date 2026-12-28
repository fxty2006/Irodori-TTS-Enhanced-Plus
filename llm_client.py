"""
Irodori-TTS Enhanced: LLM Client (llm_client.py)
Gemini REST API およびローカルOllamaとの通信、モデル一覧取得・汎用バージョンソート、
感情絵文字付与プロンプトおよび思考タグ除去クリーンアップを担う独立モジュール。
"""

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, List, Optional

# 使用可能な感情制御絵文字パレット一覧
AVAILABLE_EMOJIS_TEXT = (
    "👂(囁き/耳元の音)、😮‍💨(吐息/溜息/寝息)、⏸️(間/沈黙)、🤭(笑い/くすくす)、🥵(喘ぎ/うめき声)、📢(エコー/リバーブ)、"
    "😏(からかう/甘える)、🥺(声を震わせる/自信なげ)、🌬️(息切れ/荒い息遣い)、😮(息をのむ)、👅(舐める音/咀嚼音/水音)、"
    "💋(リップノイズ)、🫶(優しく)、😭(嗚咽/泣き声/悲しみ)、😱(悲鳴/絶叫)、😪(眠そう/気だるげ)、⏩(早口/急いで)、"
    "📞(電話越し/スピーカー越し)、🐢(ゆっくりと)、🥤(唾を飲み込む音)、🤧(咳き込み/くしゃみ/咳払い)、😒(舌打ち)、"
    "😰(慌てて/動揺/緊張/どもり)、😆(喜び)、😠(怒り/不満)、😲(驚き/感嘆)、🥱(あくび)、😖(苦しげに)、😟(心配そうに)、"
    "🫣(恥ずかしそうに/照れながら)、🙄(呆れたように)、😊(楽しげに/嬉しそうに)、👌(相槌/頷く音)"
)

DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]


_EMOJI_REMOVE_RE = re.compile(
    r"[#*0-9]\ufe0f?\u20e3|[\U00010000-\U0010ffff\u23e9-\u23fa\u2600-\u2604\u2614-\u2615\u26a0\u2728\u2763\u2764\u2b50\u2b55\ufe0e\ufe0f\u200d\u20e3]"
)


def remove_emojis(text: str) -> str:
    """テキストから絵文字および不可視結合残骸を削除する（日本語の句読点・♪★☆♡♥等は保護）"""
    return _EMOJI_REMOVE_RE.sub("", text)


def clean_llm_output(output_text: str, original_text: str) -> str:
    """LLMが出力した思考タグや不要なコードブロックを安全に除去する"""
    if not output_text:
        return ""

    # 1. 主要な思考プロセス用タグとその中身（思考テキスト）を丸ごと削除
    patterns = [
        r'<thought>.*?</thought>',
        r'<\|channel\|?>thought.*?(?:<channel\|?>|<\/thought>)',
        r'<\|im_start\|?>thought.*?(?:<\|im_end\|?>|<\/thought>)',
        r'<details>.*?</details>',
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


def sort_gemini_models(model_names: List[str]) -> List[str]:
    """Geminiモデル一覧を汎用バージョン数値タプル比較により最新・実用順にソートする"""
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

    return sorted(list(set(model_names)), key=_model_sort_key, reverse=True)


def get_gemini_models(api_key: str) -> List[str]:
    """Google Generative Language APIから利用可能なGeminiモデル一覧を取得しソートして返す"""
    key_str = str(api_key).strip()
    if not key_str:
        return DEFAULT_GEMINI_MODELS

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
                return DEFAULT_GEMINI_MODELS
            return sort_gemini_models(gemini_models)
    except Exception as e:
        print(f"[Gemini API Error] Failed to list models via HTTP: {e}")
        return DEFAULT_GEMINI_MODELS


def build_emoji_prompt(cleaned_text: str) -> str:
    """音響監督プロンプトを構築する"""
    return (
        "あなたはプロの音響監督であり、声優への演技指導を行う専門家です。\n"
        "以下のテキストの各行に、Irodori-TTS（音声合成）の感情や発声スタイルを制御するための絵文字を追加してください。\n\n"
        "【厳守事項】\n"
        "1. 元の言葉、句読点、改行の位置、全体の行数は一切変更しないでください。\n"
        "2. 以下の【使用可能な絵文字リスト】にある絵文字「のみ」を使用してください。天気や顔文字などリスト外の絵文字はシステムエラーになるため絶対に使用禁止です。\n"
        "3. 絵文字は「声のトーンの変化」や「息継ぎ（間）」を表す制御記号として扱います。文末、句読点の後、意味の切れ目などに配置してください。\n"
        "4. 過剰な装飾は不自然な音声になります。1文につき絵文字は最大でも1〜3個程度に留め、平坦な文章（ニュース等）には無理に感情の絵文字を入れず「⏸️(間)」や「😮‍💨(息継ぎ)」のみを使用してください。\n\n"
        f"【使用可能な絵文字リスト】\n{AVAILABLE_EMOJIS_TEXT}\n\n"
        "【出力例（必ずこのテイストに従うこと）】\n"
        "入力：今日26日は、前線や低気圧の影響で西から雨の範囲が広がり、九州や四国などで局地的に激しい雨が降るでしょう。\n"
        "出力：今日26日は、⏸️前線や低気圧の影響で西から雨の範囲が広がり、⏸️九州や四国などで局地的に激しい雨が降るでしょう。😮‍💨\n\n"
        "入力：ちょっと待ってよ！なんでそんなこと言うの？私,信じてたのに…\n"
        "出力：ちょっと待ってよ！😲なんでそんなこと言うの？😠私、信じてたのに…😭\n\n"
        "入力：あのね、私、ずっと前からあなたのことが……\n"
        "出力：あのね、⏸️私、🫣ずっと前からあなたのことが……🥺\n\n"
        f"テキスト:\n{cleaned_text}"
    )


def unload_ollama_model(model_name: str) -> bool:
    """Ollamaの指定モデルをVRAMから即座に解放（アンロード）する"""
    try:
        url = "http://localhost:11434/api/generate"
        payload = {"model": model_name, "keep_alive": 0}
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=5.0) as _:
            pass
        print(f"[Ollama] モデル '{model_name}' のVRAMを正常に解放しました。")
        return True
    except Exception as e:
        print(f"[Ollama] VRAM解放リクエスト中に軽微な例外 (無視可): {e}")
        return False


def add_emojis(
    llm_type: str,
    api_key: str,
    model_name: str,
    text: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    warning_callback: Optional[Callable[[str], None]] = None,
    info_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """Gemini APIまたはローカルOllamaを用いて感情絵文字を付加する"""
    def _progress(ratio: float, desc: str):
        if progress_callback:
            progress_callback(ratio, desc)

    def _warn(msg: str):
        if warning_callback:
            warning_callback(msg)

    def _info(msg: str):
        if info_callback:
            info_callback(msg)

    if not text.strip():
        return text

    _progress(0.05, "[LLM] 設定の検証中...")
    cleaned_text = remove_emojis(text)
    prompt_text = build_emoji_prompt(cleaned_text)

    # 1. Ollama (Local)
    if llm_type == "Ollama (Local)":
        _progress(0.15, f"[Ollama] ローカルサーバーへ疎通確認中（モデル: {model_name}）...")
        url = "http://localhost:11434/api/generate"

        try:
            check_req = urllib.request.Request("http://localhost:11434")
            with urllib.request.urlopen(check_req, timeout=1.5) as _:
                pass
        except Exception:
            print("[Ollama API エラー] ローカルのOllamaサーバーに接続できません。未起動の可能性があります。")
            _warn("Ollamaが起動していないか、接続できません。ローカルでOllamaを起動してください。")
            return text

        payload = {
            "model": model_name,
            "prompt": prompt_text,
            "stream": False,
            "keep_alive": 0,  # 絵文字付与完了と同時にモデルをVRAMから即座にアンロード
            "options": {"temperature": 0.4},
        }

        print(f"\n[Ollama API] --- 絵文字自動付与処理 開始 (ローカル) ---")
        print(f"[Ollama API] 使用モデル: {model_name}")
        print(f"[Ollama API] 入力テキスト文字数: {len(text)} 文字")

        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})

        try:
            _progress(0.30, f"[Ollama] リクエスト送信完了。モデル推論中...")
            print("[Ollama API] ローカルサーバーへリクエスト送信中 (タイムアウト制限: 180秒)...")
            with urllib.request.urlopen(req, timeout=180.0) as response:
                _progress(0.80, "[Ollama] レスポンス受信成功。データ解析中...")
                res_body = response.read().decode('utf-8')
                result = json.loads(res_body)
                output_text = result.get('response')
                if not output_text:
                    print("[Ollama API エラー] 応答データ内に 'response' キーが見つかりません。")
                    _warn("Ollama: レスポンスが空でした。元のテキストを返却します。")
                    unload_ollama_model(model_name)
                    return text

                _progress(0.90, "[Ollama] 思考タグ除去および絵文字整合性を検証中...")
                output_text = clean_llm_output(output_text, cleaned_text)
                print(f"[Ollama API] 絵文字付与成功。出力テキスト文字数: {len(output_text)} 文字")
                # 念押しでVRAM即時解放を確実に実行
                unload_ollama_model(model_name)
                print(f"[Ollama API] -----------------------------------------\n")
                _progress(1.0, "[Ollama] 絵文字付与完了 ＆ VRAM解放完了！")
                _info("Ollama (ローカルLLM) による絵文字付与が完了し、VRAMを即座に解放しました。")
                return output_text
        except Exception as e:
            print(f"[Ollama API 接続エラー] 例外発生: {str(e)}")
            _warn(f"Ollama接続エラー: {str(e)}\nローカルでOllamaが起動し、モデルがインストールされているか確認してください。")
            unload_ollama_model(model_name)
            return text

    # 2. Gemini API
    else:
        if not api_key:
            print("[Gemini API 警告] APIキーが指定されていません。処理をスキップします。")
            _warn("LLM SettingsでAPIキーの入力が必要です。")
            return text

        _progress(0.15, f"[Gemini] Google AI Studio へ接続準備中（モデル: {model_name}）...")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"

        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {"temperature": 0.4},
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
            ],
        }

        masked_key = api_key[:6] + "..." + api_key[-4:] if len(api_key) > 10 else "INVALID_KEY"
        print(f"\n[Gemini API] --- 絵文字自動付与処理 開始 ---")
        print(f"[Gemini API] 使用モデル: {model_name}")
        print(f"[Gemini API] 使用APIキー: {masked_key}")
        print(f"[Gemini API] 入力テキスト文字数: {len(text)} 文字")

        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})

        try:
            _progress(0.35, f"[Gemini] APIサーバーへリクエスト送信中（推論待機中）...")
            print("[Gemini API] APIサーバーへリクエスト送信中 (タイムアウト制限: 30秒)...")
            with urllib.request.urlopen(req, timeout=30.0) as response:
                _progress(0.80, "[Gemini] レスポンス受信成功。データ解析中...")
                res_body = response.read().decode('utf-8')
                result = json.loads(res_body)

                candidates = result.get('candidates')
                if not candidates:
                    print("[Gemini API エラー] 応答データ内に 'candidates' キーが見つかりません。")
                    _warn("Gemini API: 応答候補が空でした。元のテキストを返却します。")
                    return text

                candidate = candidates[0]
                finish_reason = candidate.get('finishReason', 'UNKNOWN')
                content = candidate.get('content')
                if not content:
                    print(f"[Gemini API エラー] contentキーが存在しません。生成スキップ: {finish_reason}")
                    _warn(f"Gemini API: コンテンツ生成がスキップされました (理由: {finish_reason})")
                    return text

                parts = content.get('parts')
                if not parts or not parts[0].get('text'):
                    print("[Gemini API エラー] content.parts 内に有効なテキストデータが見つかりません。")
                    return text

                _progress(0.90, "[Gemini] 思考タグ除去および絵文字整合性を検証中...")
                output_text = parts[0]['text'].strip()
                output_text = clean_llm_output(output_text, cleaned_text)
                print(f"[Gemini API] 絵文字付与成功。出力テキスト文字数: {len(output_text)} 文字")
                print(f"[Gemini API] -----------------------------------------\n")
                _progress(1.0, "[Gemini] 絵文字付与完了！")
                _info(f"Gemini API ({model_name}) による絵文字付与が完了しました。")
                return output_text
        except urllib.error.HTTPError as e:
            error_msg = e.read().decode('utf-8')
            print(f"[Gemini API HTTPエラー] ステータスコード: {e.code}")
            print(f"[Gemini API HTTPエラー詳細]:\n{error_msg}\n")
            if e.code == 503:
                _warn(f"Gemini API一時過負荷 (503): {model_name} は現在需要集中しています。別モデルをお試しください。")
            else:
                _warn(f"Gemini APIエラー ({e.code}): 通信に失敗しました。詳細はCMDを確認してください。")
            return text
        except Exception as e:
            print(f"[Gemini API 接続エラー] 例外発生: {str(e)}")
            _warn(f"通信エラー: {str(e)}")
            return text
