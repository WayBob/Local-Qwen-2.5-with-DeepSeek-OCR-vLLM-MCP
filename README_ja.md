# Local Qwen 2.5 with DeepSeek-OCR (vLLM & MCP)

[English](README.md) | [日本語](README_ja.md)

ローカル/リモートvLLM（Qwen 2.5）およびクラウドAPIをサポートし、DeepSeek OCRをリモートMCPサーバーとして統合したLangGraph ReActエージェント。

## 🚀 クイックスタートガイド

### 1. インストール

まず、リポジトリをクローンし、ローカルマシン（クライアント）に依存関係をインストールします。

```bash
git clone <repository_url>
cd multimodal
uv sync
```

### 2. バックエンドのセットアップ（リモートGPUサーバー）

モデルを実行するには、**2つのデバイス**（または1つの強力なデバイス上の別プロセス）が必要です。

#### デバイス A: メインLLM（Qwen 2.5）の実行

GPUサーバーで以下のコマンドを実行して、ツール呼び出しサポート付きでQwenモデルを提供します：

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ \
  --dtype auto \
  --trust-remote-code \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --quantization awq
```

#### デバイス B: DeepSeek OCRの実行

DeepSeek OCRは専用ツールとして機能します。このデバイスでモデルとMCPサーバーラッパーの両方を起動する必要があります。

1.  **このデバイスに `src/deepseek_ocr` が存在することを確認してください。**
2.  **OCR用vLLMサーバーの起動:**

    ```bash
    vllm serve deepseek-ai/DeepSeek-OCR \
      --logits-processors vllm.model_executor.models.deepseek_ocr:NGramPerReqLogitsProcessor \
      --no-enable-prefix-caching \
      --mm-processor-cache-gb 0
    ```

3.  **OCR MCPサーバーの起動:**

    これはDeepSeek OCRモデルをラップし、エージェントが呼び出せるMCPサーバーとして機能します。

    ```bash
    # デバイスBのプロジェクトルートで実行してください
    uv run src/deepseek_ocr/server.py --port 3002
    ```

### 3. クライアント設定

ローカルマシン（リポジトリをクローンした場所）に戻ります：

1.  **`models_config.json`の更新**: "Qwen 2.5"の `base_url` をデバイスAのIPアドレス（例: `http://<device_a_ip>:8000/v1`）に設定します。
2.  **`mcp_config.json`の更新**: "DeepSeekOCR"の `url` をデバイスBのMCPサーバー（例: `http://<device_b_ip>:3002/mcp`）に設定します。

### 4. エージェントの実行

これで、ローカルマシンでエージェントを起動できます。

```bash
# モデルを対話的に選択
python vllm_agent.py

# モデルを直接指定
python vllm_agent.py --model vllm/qwen2.5-14b-instruct-awq

# セルフチェックをスキップ
python vllm_agent.py --no-self-check
```

## 📁 プロジェクト構成

```
multimodal/
├── models_config.json      # モデル設定（vLLM + API）
├── mcp_config.json         # MCPサーバー設定
├── llm_manager.py          # LLMマネージャー
├── mcp_manager.py          # MCPクライアントマネージャー
├── vllm_agent.py           # メインエージェントプログラム ⭐
└── AGENT_SETUP.md          # 技術ドキュメント完全版
```

## 🎯 機能

- ✅ リモートvLLMデプロイのサポート（Qwen 2.5）
- ✅ MCP経由のリモートDeepSeek OCR統合
- ✅ 複数のクラウドAPIプロバイダーへの対応
- ✅ 会話履歴の自動管理
- ✅ 耐障害性設計
- ✅ 対話的なモデル選択

