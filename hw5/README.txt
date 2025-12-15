1) See hw1 if you'd like to see installation instructions. You do NOT have to redo them.
2) See the PDF for the rest of the instructions.

conda activate cs285

# 1) 移除可能的 CPU 版 torch（避免混装/覆盖）
conda remove -y pytorch torchvision torchaudio
pip uninstall -y torch torchvision torchaudio

# 2) 安装 CUDA 版 PyTorch（推荐）
conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
