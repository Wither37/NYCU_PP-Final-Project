set -u
cd ~/NYCU_PP-Final-Project
PY=/home_nfs/yclai/miniconda3/envs/kkm/bin/python
export TMPDIR=/home_nfs/yclai/tmp MPLCONFIGDIR=/home_nfs/yclai/tmp/mpl
mkdir -p plots
for d in vs_n vs_d vs_k datasets cpu_threads; do $PY scripts/collect.py results/$d > /dev/null; done
for b in 24 48; do
  $PY scripts/plot.py results/vs_n/runs.csv --x n --y s_ms_med --filter p_budget_gb=$b --logx --logy \
      --title "S time vs n (d=50, k=10, budget $b GB, RTX A6000)" -o plots/vs_n_${b}g.pdf
  $PY scripts/plot.py results/vs_n/runs.csv --x n --y s_ms_med --filter p_budget_gb=$b --logx --logy \
      --title "S time vs n (d=50, k=10, budget $b GB, RTX A6000)" -o plots/vs_n_${b}g.png
done
for e in pdf png; do
  $PY scripts/plot.py results/vs_d/runs.csv --x d --y s_ms_med --logx --logy \
      --title "S time vs d (n=40k, k=10, 48 GB, RTX A6000)" -o plots/vs_d.$e
  $PY scripts/plot.py results/vs_k/runs.csv --x k --y s_ms_med --logx \
      --title "S time vs k (n=40k, d=50, 48 GB, RTX A6000)" -o plots/vs_k.$e
  $PY scripts/plot.py results/cpu_threads/runs.csv --x threads --y iter_ms_med --speedup --logx \
      --title "CPU OpenMP scaling (n=20k, d=50, k=10, gpu7)" -o plots/cpu_scaling.$e
  $PY scripts/roofline.py results/vs_d results/vs_n results/vs_k -o plots/roofline.$e
done
ls -la plots
