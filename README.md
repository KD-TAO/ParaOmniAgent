<div align="center">

<img src="assets/logo.png" alt="ParaOmniAgent logo" width="112">

# ParaOmniAgent

### Towards Native Omnimodal Agent with Active Tool Use and Parallel Collaboration

<a href="https://kd-tao.github.io/">Keda Tao</a><sup>1,2,3,†,‡</sup> · <a href="https://patrick-tssn.github.io/">Yuxuan Wang</a><sup>3,†</sup> · <a href="https://harryhsing.github.io/">Zhenghao Xing</a><sup>4</sup> · Minghao Han<sup>5,3,‡</sup> · <a href="https://kurt232.github.io/">Wenjie Du</a><sup>2</sup><br>
Qize Yang<sup>3</sup> · Yunfei Chu<sup>3</sup> · Yangze Li<sup>3</sup> · Pheng-Ann Heng<sup>4</sup> · <a href="https://jxu-thu.github.io/">Jin Xu</a><sup>3</sup> · <a href="https://huanwang.tech/">Huan Wang</a><sup>2,∗</sup>

<sup>1</sup> Zhejiang University · <sup>2</sup> Westlake University · <sup>3</sup> Alibaba Token Hub, Alibaba Group · <sup>4</sup> CUHK · <sup>5</sup> Fudan University

<sup>†</sup> Equal contribution. <sup>‡</sup> Work done as an intern at Qwen Team, Alibaba Token Hub. <sup>∗</sup> Corresponding author.

<p align="center">
  <img src="assets/institutions/westlake-logo.png" alt="Westlake University" height="32">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/institutions/zju-logo.png" alt="Zhejiang University" height="32">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/institutions/encode-logo.svg" alt="ENCODE Lab" height="22">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/institutions/qwen-logo.png" alt="Qwen" height="28">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/institutions/cuhk-logo.png" alt="The Chinese University of Hong Kong" height="24">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/institutions/fudan-logo.png" alt="Fudan University" height="30">
</p>

<p align="center">
  <a href="https://kd-tao.github.io/ParaOmniAgent/"><img src="assets/badge-webpage.svg" alt="WebPage: Live" height="28"></a>
  <a href="https://arxiv.org/abs/2612.10424"><img src="assets/badge-paper.svg" alt="Paper: arXiv" height="28"></a>
  <a href="#web-demo"><img src="assets/badge-web-demo.svg" alt="Web Demo: Local" height="28"></a>
  <a href="https://qwen.ai/blog?id=qwen3.8-omni-flash"><img src="assets/badge-qwen-blog.svg" alt="Qwen3.8-Omni Blog" height="28"></a>
</p>

</div>

> [!NOTE]
> **📢 ParaOmniAgent OpenSource**
>
> - Due to certain constraints, we are unable to release the model weights.
> - However, ParaOmniAgent has been validated and integrated into the **Qwen3.8-Omni-Flash** foundation model. Try it through our harness with **Qwen3.8-Omni-Flash**!
> - We will also support future models in the **Qwen-Omni** series 😊

<a id="news"></a>

## 🔥 News

- **`2026.12.08`** 📄 Our paper is now available on [arXiv](https://arxiv.org/abs/2612.10424)!
- **`2026.12.07`** 🌟 We are excited to open-source the ParaOmniAgent harness (CLI, Python API, and local [Web Demo](#web-demo)) and launch our [Project Page](https://kd-tao.github.io/ParaOmniAgent/)!

[![ParaOmniAgent teaser: benchmark comparisons and gains across four task categories.](assets/teaser.svg)](assets/teaser.svg)

<a id="framework"></a>

## 🧩 Framework

[![ParaOmniAgent framework: cost-aware media access, direct perception, multimodal memory, and parallel sub-agent delegation.](assets/framework.svg)](assets/framework.svg)

**Direct perception** retrieves frames, audio, or synchronized clips and retains the acquired media in the main agent's multimodal memory. **Parallel delegation** assigns localized tasks to sub-agents, which process media in isolated contexts and return concise textual findings. The main agent adapts its next action to the evidence collected so far.

<a id="quick-start"></a>

## 🚀 Quick Start

### Installation

Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### API Configuration

Configure your DashScope API key in your shell or in a `.env` file in the repository root:

```bash
export DASHSCOPE_API_KEY="your-api-key"
```

Or create `.env`:

```bash
echo 'DASHSCOPE_API_KEY="your-api-key"' > .env
```

The public runtime defaults to `qwen3.8-omni-flash`. Inspect the available video-question arguments with:

```bash
paraomniagent --help
paraomniagent run --help
```

### CLI

ParaOmniAgent needs Python 3.10 or later and `ffmpeg` / `ffprobe` on the `PATH`. Ask a question about a local video:

```bash
paraomniagent run --video path/to/video.mp4 --question "What is shown in this video?"
```

Common options:

- `--show-thinking`: print the main agent's thinking for each round (hidden by default).
- `--quiet`: print only the final answer and the saved `trajectory.json` path.
- `--json`: print the saved record as JSON.
- `--media-store base64`: send media inline instead of uploading (useful for short videos without an upload endpoint).
- `--keep-media`: keep extracted frames, audio, and clips on disk after the run (deleted automatically by default).
- `--option "Choice A" --option "Choice B"`: ask a multiple-choice question (repeat `--option` for each choice).

### Python API

You can also call ParaOmniAgent directly from Python (reads `DASHSCOPE_API_KEY` from your environment or `.env` automatically):

```python
from paraomniagent import run_agent

result = run_agent(
    video="path/to/video.mp4",
    question="What is shown in this video?",
)

print(result.record.answer)
print(result.trajectory_path)
```

Common arguments:

- `verbose=False`: disable live terminal progress output (`True` by default; prints rounds and tool calls without repeating the final answer).
- `show_thinking=True`: print the main agent's thinking for each round (`False` by default, when `verbose=True`).
- `options=["Choice A", "Choice B"]`: ask a multiple-choice question (`result.record.choice` returns the selected option).
- `media_store="base64"`: send media inline instead of uploading.
- `keep_media=True`: keep extracted frames, audio, and clips on disk (`False` by default).
- `config=AgentConfig(output_dir="runs", max_rounds=32)`: customize the output directory or round limit.
- `listeners=[callback]`: attach custom event callbacks for programmatic progress tracking.

<a id="web-demo"></a>

## 🎬 Web Demo

Run the interactive web demo locally to upload a video, ask a question, and watch the agent explore the video in real time:

```bash
python -m pip install -e ".[demo]"
paraomniagent demo
```

Then open `http://127.0.0.1:7860`:

- Reads `DASHSCOPE_API_KEY` from your environment or `.env`.
- Supports multi-turn follow-up questions below the video while preserving prior conversation and multimodal context.
- Supports downloading `trajectory.json` or a `.zip` with extracted media.
- Cleans up extracted media automatically; pass `--keep-media` to keep files on disk (`paraomniagent demo --help` for port and upload limits).

> [!NOTE]
> The open-source harness and local Web Demo are actively maintained and may still have rough edges. If you encounter any issues or have suggestions for improvement, feel free to open an [issue](https://github.com/KD-TAO/ParaOmniAgent/issues) or submit a pull request—feedback and contributions are warmly welcome!

<a id="experimental-results"></a>

## 📊 Experimental Results

[![Table 1 from the ParaOmniAgent paper: main results on audio-visual understanding benchmarks.](assets/table-1.svg)](assets/table-1.svg)

<a id="citation"></a>

## 📚 Citation

If you find ParaOmniAgent useful in your research, please consider citing our paper:

```bibtex
@article{tao2026paraomniagent,
  title={ParaOmniAgent: Towards Native Omnimodal Agent with Active Tool Use and Parallel Collaboration},
  author={Tao, Keda and Wang, Yuxuan and Xing, Zhenghao and Han, Minghao and Du, Wenjie and Yang, Qize and Chu, Yunfei and Li, Yangze and Heng, Pheng-Ann and Xu, Jin and Wang, Huan},
  journal={arXiv preprint arXiv:2612.10424},
  year={2026}
}
```

<a id="license"></a>

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
