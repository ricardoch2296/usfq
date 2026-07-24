#!/bin/bash
set -e
cd /home/rchaves/talleres
sed -i 's/\r$//' launch_nb.sh
chmod +x launch_nb.sh
if [ ! -e UrbanSound8K ]; then
  ln -s /home/kcardenasl/Deep_Learning/CRNN/UrbanSound8K UrbanSound8K
fi
ls -la UrbanSound8K/metadata/UrbanSound8K.csv
rm -f ctransformer_urbansound.DONE ctransformer_urbansound.log
bash launch_nb.sh ctransformer_urbansound.ipynb 1
tmux ls
# BERT plot (background)
nohup docker run --rm -v /home/rchaves/talleres:/workspace -w /workspace \
  nvcr.io/nvidia/pytorch:24.07-py3 \
  bash -lc 'pip install -q pandas matplotlib && python _finish_bert_plot.py' \
  > bert_plot.log 2>&1 &
echo "GPT DONE file:" $(ls gpt_hf_lightning.DONE 2>/dev/null || echo missing)
