#!/bin/bash
# Lanza uno o más .ipynb en Docker+GPU en tmux (H200).
# Uso: bash run-notebooks-docker-remote.sh simplecnn.ipynb complexcnn.ipynb
set -e
WORKDIR=/home/rchaves/talleres
cd "$WORKDIR"
mkdir -p data datacifar

prepare_cifar() {
  local dest=$1
  if [ ! -d "$dest/data_batch_1" ]; then
    SRC=/home/oguano/Apren_Prof/Lab_1/cifar-10-batches-py
    if [ -d "$SRC/data_batch_1" ]; then
      echo "Copiando CIFAR -> $dest"
      mkdir -p "$(dirname "$dest")"
      cp -r "$SRC" "$dest"
    fi
  fi
}

prepare_cifar data/cifar-10-batches-py
prepare_cifar datacifar/cifar-10-batches-py
# simplecnn usa ./datacifar; reutilizar copia en data/ si ya existe
if [ -d data/cifar-10-batches-py/data_batch_1 ] && [ ! -d datacifar/cifar-10-batches-py/data_batch_1 ]; then
  mkdir -p datacifar
  cp -r data/cifar-10-batches-py datacifar/
fi

launch() {
  local nb=$1
  local gpu=$2
  local base="${nb%.ipynb}"
  local session="nb-$base"

  if grep -q 'NUM_WORKERS = 4' "$nb" 2>/dev/null; then
    sed -i 's/NUM_WORKERS = 4/NUM_WORKERS = 0/' "$nb"
  fi

  tmux kill-session -t "$session" 2>/dev/null || true
  rm -f "${base}.DONE" "${base}.log"

  tmux new-session -d -s "$session" \
  "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -e CUDA_VISIBLE_DEVICES=$gpu \
    -v $WORKDIR:/workspace -w /workspace \
    nvcr.io/nvidia/pytorch:24.07-py3 bash -lc \"
pip install -q lightning papermill torchmetrics rich matplotlib ipykernel &&
python -m ipykernel install --user --name python3 --display-name python3 &&
python -c \\\"import torch; print('CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.current_device())\\\" &&
python -m papermill $nb $nb -k python3
\" 2>&1 | tee ${base}.log; echo done > ${base}.DONE"

  echo "OK tmux $session (CUDA_VISIBLE_DEVICES=$gpu)"
}

gpu=0
for nb in "$@"; do
  launch "$nb" "$gpu"
  gpu=$((gpu + 1))
done
