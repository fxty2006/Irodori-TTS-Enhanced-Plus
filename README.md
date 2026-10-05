# Irodori-TTS Enhanced Plus (v0.2.0-v4-enhance / Dev)

[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

本リポジトリは、[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（本家）の最新推論コア（**v4.1-Small, MeanFlow 4step, v4-Large**）を基盤に、有志の複数行対応スクリプト（第一世代エンハンス版）を経て、音質ノイズ対策・LLM感情絵文字アシスト・スレートUI刷新を施した **fxty2006 (CharanPoran)** による拡張開発プロジェクトです。

---

## 3つの系譜と機能比較表 (3 Versions Comparison)

| 機能・仕様 | ① 本家 (Aratako/Irodori-TTS) | ② 第一世代エンハンス版 | ③ 当・魔改造版 (Irodori-TTS-Enhanced-Plus) |
|---|---|---|---|
| **作者 / 開発者** | Aratako 氏 | 有志コミュニティ非公式スクリプト | **fxty2006 (CharanPoran)** |
| **スクリプト名** | `gradio_app.py` / `gradio_app_voicedesign.py` | `gradio_app_enhance.py` (初期) | **`gradio_app_enhance.py` (最新統合版)** |
| **対象モデル** | v4.1-Small / MeanFlow / v4-Large / v3 | v3モデル中心 | **v4.1-Small / MeanFlow / v4-Large / v3 全対応** |
| **テキスト入力** | 1行単一テキスト | 複数行一括連続生成 | **複数行一括連続生成 (最大50行)** |
| **音声結合 (Merge)** | なし | あり (基本結合) | **あり (前後・行間無音秒数をミリ秒制御)** |
| **音質・ノイズ対策** | なし | なし | **語尾フェードアウト (ブツ切り防止)**<br>**振幅トリミング (閾値 & マージンms)** |
| **感情表現アシスト** | 手動絵文字入力 | Gemini 2.5 Flash のみ | **Gemini API (BLOCK_NONE) & Ollama (Local)**<br>**ワンタップ感情絵文字パレットUI** |
| **Voice Design** | 単発Caption指定 | 非対応 | **行別動的感情切り替え (Line-by-Line Dynamic Emotion)** |
| **推論速度** | 40step (RF) / 4step (MeanFlow) | 40step固定 | **MeanFlow 4step 自動切替対応 (超高速)** |
| **発話時間予測** | 自動 Duration 推定 | 手動秒数固定 | **自動 Duration 推定 ＋ 手動微調整** |
| **設定永続化** | なし (起動毎リセット) | なし | **`irodori_config.json` への自動保存・復元** |
| **フォルダ選択** | パス手動入力 | パス手動入力 | **Windows GUI フォルダ選択ダイアログ** |
| **UIデザイン** | Gradio標準テーマ | Gradio標準テーマ | **カード型枠組み・スレートヘッダー帯**<br>**ダークモード / ライトモード完全両対応** |

---

## 本家 (Aratako/Irodori-TTS) のコア技術とアーキテクチャ

本家リポジトリ（コミット `89f9d8f`）の最新アーキテクチャをそのまま継承しています。

- **Flow Matching TTS**: DACVAE 連続潜在空間上の Rectified Flow Diffusion Transformer (RF-DiT)
- **MeanFlow 蒸留モデル (MF)**: 通常30〜40ステップ必要な推論を、わずか **4ステップ** で高品質出力可能
- **Multi-modal Voice Design**: テキスト、参照音声（最大120秒）、声質キャプションによる 3-branch conditioning
- **Automatic Duration Prediction**: テキスト長からモデルが最適秒数を自動算出（`FIXED_SECONDS` の廃止）
- **Speaker Inversion**: 学習済み話者埋め込みトークン（`*.speaker.safetensors`）の読み込み対応
- **電子透かし (SilentCipher)**: 生成音声への知覚困難な電子透かしの自動埋め込み

---

## 利用規約と倫理規定 (Ethics & License)

- **ライセンス**: **MIT License** (`Copyright (c) 2026 Aratako` / `Copyright (c) 2026 fxty2006`)
- **倫理制限 (本家モデルカード準拠)**:
  1. **無断での音声クローンの禁止**: 実在人物（声優・著名人等）の音声を本人の明示的同意なくクローンしないこと。
  2. **欺瞞コンテンツの禁止**: ディープフェイクや虚偽情報の拡散を目的とした音声生成を行わないこと。
  3. **参照音声の尊重**: 著作権・肖像権を侵害する音源を無断で使用しないこと。
  4. **なりすまし・悪用の禁止**。

---

## 謝辞 (Acknowledgments)

- **Aratako 氏**: 素晴らしい日本語音声合成モデル「Irodori-TTS」の開発およびオープンソース公開に深く感謝いたします。
- **ymorisige 氏**: 複数行テキスト生成と音声マージの原型となる第一世代エンハンス版スクリプトを公開された有志開発者様に感謝いたします。
