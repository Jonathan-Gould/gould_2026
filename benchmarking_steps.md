Steps to benchmark:
```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference

sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer 
sudo systemctl stop snapd.service snapd.socket
sudo systemctl stop cron

sudo nmcli networking off
ping 8.8.8.8 # test if networking is really off

mamba activate gould_2026
which python

make -B -n output/benchmark_prosvd_kf.csv

sudo nice -n -20 su jgould -c "/home/jgould/miniconda3/envs/gould_2026/bin/python figure_code/benchmarking/record_benchmark_run.py --output output/benchmark_prosvd_kf.csv --dimred_type prosvd"

python figure_code/benchmarking/record_benchmark_run.py --output output/benchmark_prosvd_kf.csv --dimred_type prosvd

sudo nmcli networking on
```
