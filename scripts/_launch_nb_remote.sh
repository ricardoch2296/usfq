#!/bin/bash
set -e
cd /home/rchaves/talleres

NB="$1"
GPU="$2"
BASE="${NB%.ipynb}"
SESSION="nb-${BASE}"
US8K_SRC="/home/kcardenasl/Deep_Learning/CRNN/UrbanSound8K"

tmux kill-session -t "$SESSION" 2>/dev/null || true
rm -f "${BASE}.DONE" "${BASE}.log"

# Script interno para evitar líos de comillas en tmux
RUNNER="/home/rchaves/talleres/_run_${BASE}.sh"
cat > "$RUNNER" <<EOF
#!/bin/bash
set -e
cd /home/rchaves/talleres
docker run --rm --gpus all --ipc=host \\
  -e CUDA_VISIBLE_DEVICES=${GPU} \\
  -v /home/rchaves/talleres:/workspace \\
  -v ${US8K_SRC}:/workspace/UrbanSound8K:ro \\
  -w /workspace \\
  nvcr.io/nvidia/pytorch:24.07-py3 \\
  bash -lc 'pip install -q "transformers>=4.40,<5" lightning papermill torchmetrics rich matplotlib ipykernel datasets scikit-learn seaborn pytorch-lightning torchinfo soundfile librosa && python -m ipykernel install --user --name python3 --display-name python3 && python -c "import torch; print(torch.cuda.is_available(), torch.__version__)" && ls -la UrbanSound8K/metadata/UrbanSound8K.csv && python -m papermill ${NB} ${NB} -k python3' \\
  2>&1 | tee ${BASE}.log
echo done > ${BASE}.DONE
EOF
chmod +x "$RUNNER"
sed -i 's/\r$//' "$RUNNER"

tmux new-session -d -s "$SESSION" "$RUNNER"
echo "OK $SESSION GPU=$GPU US8K mounted"
