# Local Qwen 2.5 with DeepSeek-OCR (vLLM & MCP)

[English](README.md) | [日本語](README_ja.md)

LangGraph ReAct Agent supporting local/remote vLLM (Qwen 2.5) and cloud APIs, integrated with DeepSeek OCR as a remote MCP server.

## 🚀 Quick Start Guide

### 1. Installation

First, clone the repository and install dependencies on your local machine (the client).

```bash
git clone <repository_url>
cd multimodal
uv sync
```

### 2. Backend Setup (Remote GPU Servers)

You need **two devices** (or separate processes on one powerful device) to run the models.

#### Device A: Run the Main LLM (Qwen 2.5)

Run the following command on your GPU server to serve the Qwen model with tool calling support:

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ \
  --dtype auto \
  --trust-remote-code \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --quantization awq
```

#### Device B: Run DeepSeek OCR

DeepSeek OCR acts as a specialized tool. You need to start both the model and the MCP server wrapper on this device.

1.  **Ensure `src/deepseek_ocr` exists on this device.**
2.  **Start the vLLM Server for OCR:**

    ```bash
    vllm serve deepseek-ai/DeepSeek-OCR \
      --logits-processors vllm.model_executor.models.deepseek_ocr:NGramPerReqLogitsProcessor \
      --no-enable-prefix-caching \
      --mm-processor-cache-gb 0
    ```

3.  **Start the OCR MCP Server:**

    This wraps the DeepSeek OCR model as an MCP server that the agent can call.

    ```bash
    # Run this in the project root on Device B
    uv run src/deepseek_ocr/server.py --port 3002
    ```

### 3. Client Configuration

Back on your local machine (where you cloned the repo):

1.  **Update `models_config.json`**: Set the `base_url` for "Qwen 2.5" to point to Device A's IP address (e.g., `http://<device_a_ip>:8000/v1`).
2.  **Update `mcp_config.json`**: Set the `url` for "DeepSeekOCR" to point to Device B's MCP server (e.g., `http://<device_b_ip>:3002/mcp`).

### 4. Run the Agent

Now you can start the agent on your local machine.

```bash
# Interactive model selection
python vllm_agent.py

# Specify model directly
python vllm_agent.py --model vllm/qwen2.5-14b-instruct-awq

# Skip self-check
python vllm_agent.py --no-self-check
```

## 📁 Project Structure

```
multimodal/
├── models_config.json      # Model configuration (vLLM + API)
├── mcp_config.json         # MCP server configuration
├── llm_manager.py          # LLM Manager
├── mcp_manager.py          # MCP Client Manager
├── vllm_agent.py           # Main Agent Program ⭐
└── AGENT_SETUP.md          # Full Technical Documentation
```

## 🎯 Features

- ✅ Remote vLLM deployment support (Qwen 2.5)
- ✅ Remote DeepSeek OCR integration via MCP
- ✅ Multiple cloud API providers support
- ✅ Automatic conversation history management
- ✅ Fault-tolerant design
- ✅ Interactive model selection

