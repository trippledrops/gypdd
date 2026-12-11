tmux new -s lf
cd /workspace/work/LLaMA-Factory
GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 llamafactory-cli webui

#edit port to add 7860 for UI
